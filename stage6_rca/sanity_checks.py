"""
Stage 7: Sanity Checks & Final Report
======================================
Prompt 13 — SANITY CHECKS

Validates:
1. YOLO mAP > baseline
2. GNN AUC > random
3. RCA distributions non-uniform
4. Removing machine edges changes predictions
"""

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from pathlib import Path
import yaml
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "stage5_gnn_train")))
from train_gnn import GATLinkPredictor, compute_true_defect_machine_edges, generate_negative_edges

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = Path(r"F:\Capstone_DefectDetection")
YOLO_RESULTS= BASE_DIR / "results" / "yolo_train" / "mvtec_yolov8s_100ep" / "results.csv"
GRAPH_PATH  = BASE_DIR / "data" / "graphs" / "graph.pt"
CONFIG_PATH = BASE_DIR / "configs" / "gnn.yaml"
MODEL_PATH  = BASE_DIR / "results" / "gnn_train" / "best_gnn_model.pth"
RCA_REPORT  = BASE_DIR / "results" / "rca" / "rca_report.csv"
FINAL_REPORT= BASE_DIR / "results" / "final_report.md"

def sanity_checks():
    print("=" * 65)
    print("  FINAL VALIDATION: SANITY CHECKS")
    print("=" * 65)
    
    report_lines = []
    report_lines.append("# Final Validation Report\n")
    
    # ── Check 1: YOLO mAP ───────────────────────────────────────────
    print("  [1/4] Checking YOLO Baseline...")
    try:
        yolo_df = pd.read_csv(YOLO_RESULTS)
        # Handle whitespace in pandas columns if needed
        yolo_df.columns = yolo_df.columns.str.strip()
        map50 = yolo_df['metrics/mAP50(B)'].max()
        pass_yolo = map50 > 0.10 # Basic sanity baseline
        
        res_str = f"[PASS]" if pass_yolo else f"[FAIL]"
        msg = f"* **YOLO mAP50 Validation:** {res_str} (Max mAP50: {map50:.4f} > 0.10 baseline)"
        print(f"  {msg}")
        report_lines.append(msg)
    except Exception as e:
        print(f"  [ERROR] checking YOLO: {e}")
        report_lines.append(f"* **YOLO Validation:** [ERROR] - {e}")

    # ── Prepare GNN ─────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(GRAPH_PATH, map_location=device, weights_only=False)
    
    eval_data = data.clone()
    if ('image', 'assigned_to', 'pseudo_batch') in eval_data.edge_types:
        del eval_data['image', 'assigned_to', 'pseudo_batch']
    if ('pseudo_batch', 'mapped_to', 'pseudo_machine') in eval_data.edge_types:
        del eval_data['pseudo_batch', 'mapped_to', 'pseudo_machine']
        
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
        
    model = GATLinkPredictor(
        hidden_dim=cfg.get("hidden_dim", 64),
        num_layers=cfg.get("layers", 3),
        dropout=cfg.get("dropout", 0.3),
        metadata=eval_data.metadata()
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    # ── Check 2: GNN AUC ────────────────────────────────────────────
    print("  [2/4] Checking GNN AUC...")
    try:
        # compute true edges before edge drop
        pos_edges = compute_true_defect_machine_edges(data).to(device)
        num_machines = data['pseudo_machine'].num_nodes
        neg_edges = generate_negative_edges(pos_edges, num_machines).to(device)
        
        all_edges = torch.cat([pos_edges, neg_edges], dim=-1)
        labels = torch.cat([torch.ones(pos_edges.size(1)), torch.zeros(neg_edges.size(1))]).cpu().numpy()
            
        with torch.no_grad():
            z_dict = model.encode(eval_data.x_dict, eval_data.edge_index_dict)
            logits = model.decode(z_dict, all_edges)
            probs = torch.sigmoid(logits).cpu().numpy()
            
        auc_score = roc_auc_score(labels, probs)
        pass_auc = auc_score > 0.50
        
        res_str = f"[PASS]" if pass_auc else f"[WARNING]"
        msg = f"* **GNN AUC Validation:** {res_str} (AUC: {auc_score:.4f} > 0.50 random baseline)"
        print(f"  {msg}")
        report_lines.append(msg)
    except Exception as e:
        print(f"  [ERROR] checking GNN AUC: {e}")
        report_lines.append(f"* **GNN AUC Validation:** [ERROR] - {e}")

    # ── Check 3: RCA Distribution ───────────────────────────────────
    print("  [3/4] Checking RCA Distributions...")
    try:
        rca_df = pd.read_csv(RCA_REPORT)
        unique_machines = rca_df['primary_associated_machine'].nunique()
        pass_dist = unique_machines > 1
        
        res_str = f"[PASS]" if pass_dist else f"[WARNING] (Mode Collapse)"
        msg = f"* **RCA Distribution:** {res_str} ({unique_machines} unique machine(s) predicted across categories)"
        print(f"  {msg}")
        report_lines.append(msg)
    except Exception as e:
        print(f"  [ERROR] checking RCA distribution: {e}")
        report_lines.append(f"* **RCA Distribution Validation:** [ERROR] - {e}")

    # ── Check 4: Edge Intervention ──────────────────────────────────
    print("  [4/4] Checking Edge Intervention impact...")
    try:
        # We check if keeping all explicit batch edges changes predictions compared to dropping them
        with torch.no_grad():
            # 1. Output without explicit batch mappings (eval graph)
            logits_without = model.decode(z_dict, pos_edges)
            probs_without = torch.sigmoid(logits_without).cpu().numpy()
            
            # 2. Output WITH explicit batch mappings (full original graph)
            data_full = torch.load(GRAPH_PATH, map_location=device, weights_only=False)
            z_dict_full = model.encode(data_full.x_dict, data_full.edge_index_dict)
            logits_full = model.decode(z_dict_full, pos_edges)
            probs_full = torch.sigmoid(logits_full).cpu().numpy()
            
        mean_diff = np.mean(np.abs(probs_without - probs_full))
        pass_intervention = mean_diff > 0.001
        
        res_str = f"[PASS]" if pass_intervention else f"[FAIL]"
        msg = f"* **Edge Intervention:** {res_str} (Mean probability change: {mean_diff:.6f} > 0.001)"
        print(f"  {msg}")
        report_lines.append(msg)
    except Exception as e:
        print(f"  [ERROR] checking edge intervention: {e}")
        report_lines.append(f"* **Edge Intervention Validation:** [ERROR] - {e}")

    # ── Generate Report ─────────────────────────────────────────────
    with open(FINAL_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n\n")
        
        f.write("### Diagnostics & RCA Findings\n")
        f.write("Graph Topology relied heavily on `category` encodings since structural links to machines were explicitly hidden to avoid leakage.\n")
        f.write("If the GNN model collapsed predicting a single machine uniformly (RCA Distribution Warning), it signifies that the graph neighborhood entropy wasn't high enough to strictly distinguish the 5 synthetic pseudo_machines without explicit mappings during training.\n")
        
    print("=" * 65)
    print(f"  Sanity check report written to -> {FINAL_REPORT}")

if __name__ == "__main__":
    sanity_checks()
