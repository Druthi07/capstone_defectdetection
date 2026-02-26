"""
Stage 6: RCA Extraction (Defect -> Machine)
========================================
Prompt 12/13 — RCA EXTRACTION (Meaningful RCA Fix 4)

After training:
1. Compute probability (sigmoid) from each defect to every machine node.
2. Rank machines by associative influence (probability) for each defect pattern.
3. Aggregate statistics per category to find the Most Associated Machine.

Output:
results/rca_report.csv
"""

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import yaml
from pathlib import Path

import sys
import os

# Ensure the stage5 model definition can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "stage5_gnn_train")))
from train_gnn import GATLinkPredictor

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = Path(r"F:\Capstone_DefectDetection")
GRAPH_DIR   = BASE_DIR / "data" / "graphs"
GRAPH_PATH  = GRAPH_DIR / "graph.pt"
CONFIG_PATH = BASE_DIR / "configs" / "gnn.yaml"
MODEL_PATH  = BASE_DIR / "results" / "gnn_train" / "best_gnn_model.pth"
CSV_PATH    = BASE_DIR / "data" / "mvtec_csv" / "detections.csv"

OUT_DIR     = BASE_DIR / "results" / "rca"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUT_DIR / "rca_report.csv"
RAW_OUT_PATH= OUT_DIR / "defect_machine_probs.csv"

def extract_rca():
    print("=" * 65)
    print("  Stage 6: RCA Extraction (Defect -> Machine)")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # Load Graph
    data = torch.load(GRAPH_PATH, map_location=device, weights_only=False)

    # Re-apply anti-leakage if necessary to match training graph structure
    if ('image', 'assigned_to', 'pseudo_batch') in data.edge_types:
        del data['image', 'assigned_to', 'pseudo_batch']
    if ('pseudo_batch', 'mapped_to', 'pseudo_machine') in data.edge_types:
        del data['pseudo_batch', 'mapped_to', 'pseudo_machine']

    num_defects = data['defect'].num_nodes
    num_machines = data['pseudo_machine'].num_nodes
    print(f"  Found {num_defects} defects and {num_machines} machines.")

    # Load Config & Model
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        
    model = GATLinkPredictor(
        hidden_dim=cfg.get("hidden_dim", 64),
        num_layers=cfg.get("layers", 3),
        dropout=cfg.get("dropout", 0.3),
        metadata=data.metadata()
    ).to(device)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    # 1. Compute Embeddings
    print("  [1/3] Computing GNN Embeddings...")
    with torch.no_grad():
        z_dict = model.encode(data.x_dict, data.edge_index_dict)

    # 2. Compute Probabilities (All Defects -> All Machines)
    print("  [2/3] Extracting Probabilities & Rankings...")
    # Create all possible pairs (D x M)
    src_indices = torch.arange(num_defects, device=device).repeat_interleave(num_machines)
    dst_indices = torch.arange(num_machines, device=device).repeat(num_defects)
    
    eval_edge_index = torch.stack([src_indices, dst_indices], dim=0)

    with torch.no_grad():
        logits = model.decode(z_dict, eval_edge_index)
        probs = torch.sigmoid(logits).cpu().numpy()

    # Reshape to [num_defects, num_machines]
    probs = probs.reshape(num_defects, num_machines)

    # Build detailed DataFrame
    raw_data = []
    
    # We will also merge original category and defect type from validations CSV
    orig_df = pd.read_csv(CSV_PATH)
    
    if len(orig_df) != num_defects:
        print("  [WARNING] Detection CSV row count does not match defect node count exactly.")
        
    for d_idx in range(num_defects):
        d_probs = probs[d_idx]
        top_m = int(np.argmax(d_probs))
        top_p = float(d_probs[top_m])
        
        row_dict = {
            "defect_node_id": d_idx,
            "top1_predicted_machine": top_m,
            "top1_probability": top_p
        }
        
        # Add probability for each machine explicitly
        for m_idx in range(num_machines):
            row_dict[f"prob_machine_{m_idx}"] = float(d_probs[m_idx])
            
        # Try retrieving orig data
        if d_idx < len(orig_df):
            row_dict["category"] = orig_df.iloc[d_idx]["category"]
            row_dict["defect_type"] = orig_df.iloc[d_idx]["defect_type"]
            row_dict["image_id"] = orig_df.iloc[d_idx]["image_id"]
            
        raw_data.append(row_dict)

    raw_df = pd.DataFrame(raw_data)
    raw_df.to_csv(RAW_OUT_PATH, index=False)

    # 3. Aggregate Statistics per Category
    print("  [3/3] Aggregating Category Statistics -> rca_report.csv")
    
    if "category" in raw_df.columns:
        agg_df = raw_df.groupby("category").agg(
            total_defects=("defect_node_id", "count"),
            median_top1_prob=("top1_probability", "median"),
            mean_top1_prob=("top1_probability", "mean"),
            # Mode calculation for most frequent associated machine
            primary_associated_machine=("top1_predicted_machine", lambda x: x.mode()[0] if not x.mode().empty else np.nan)
        ).reset_index()
        
        agg_df.to_csv(REPORT_PATH, index=False)
        print(f"  Saved report -> {REPORT_PATH}")
        print("\n  Summary:")
        print(agg_df.to_string(index=False))
    else:
        print("  Could not link categories. Only raw probs saved.")

    print("\n" + "=" * 65)
    print("  RCA EXTRACTION COMPLETE")
    print("=" * 65)

if __name__ == "__main__":
    extract_rca()
