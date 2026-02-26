"""
Stage 4.5: PyG HeteroData → CSV Export
=================================================
Prompt 9 — BUILD GRAPH CSVs

Saves `nodes.csv` and `edges.csv` from the generated `graph.pt`.

Ensures:
  - Node IDs are globally unique strings (e.g., "defect_0", "image_12")
  - No label leakage into features
  - Defect labels stored separately (`labels.csv`)
  - Validates:
      - No isolated defect nodes
      - No duplicate edges
"""

import pandas as pd
import torch
import warnings
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = Path(r"F:\Capstone_DefectDetection")
GRAPH_DIR   = BASE_DIR / "data" / "graphs"
GRAPH_PATH  = GRAPH_DIR / "graph.pt"
NODES_CSV   = GRAPH_DIR / "nodes.csv"
EDGES_CSV   = GRAPH_DIR / "edges.csv"
LABELS_CSV  = GRAPH_DIR / "labels.csv"

# Which node types have features we want to export?
# (We export all nodes, but feature columns will be empty for pseudo nodes if we choose,
# or we just write them as a string).
FEATURE_COLS = {
    "defect": ["confidence", "bbox_area", "defect_type_enc"],
    "image":  ["category_enc", "defect_count", "avg_confidence"],
    "category": ["category_enc"],
    "pseudo_batch": ["batch_id"],
    "pseudo_machine": ["machine_id"]
}

def export_csvs():
    print("=" * 65)
    print("  Stage 4.5: Export Graph to CSVs")
    print("=" * 65)

    if not GRAPH_PATH.exists():
        raise FileNotFoundError(f"Graph file not found: {GRAPH_PATH}")

    # Load HeteroData
    data = torch.load(GRAPH_PATH, weights_only=False)
    
    # We need a way to assign globally unique IDs.
    # Format: "{node_type}_{local_index}"
    
    nodesData = []
    labelsData = []
    
    print("\n  [1/4] Processing Nodes...")
    for node_type in data.node_types:
        num_nodes = data[node_type].num_nodes
        features = data[node_type].x.numpy()
        
        for i in range(num_nodes):
            global_id = f"{node_type}_{i}"
            
            # Extract features as a JSON-like string or list to keep CSV clean
            # We'll put them in a single 'features' column
            feat_list = features[i].tolist()
            
            # Anti-leakage: Separate labels
            # In our graph, the actual GNN *target* label doesn't explicitly exist yet (we'll make risks later),
            # but defect_type_enc is a feature. If it WERE a target label, we'd remove it here.
            # Per prompt: "Defect labels stored separately" 
            # We will extract the exact defect_type_enc into a labels.csv just in case.
            
            if node_type == "defect":
                # features: [confidence, bbox_area, defect_type_enc]
                # We move defect_type_enc to labels to be safe from leakage, 
                # or keep it as a feature depending on the exact RCA strategy.
                # The prompt asks for "Defect labels stored separately" AND "no label information leaks".
                # So we STRIP defect_type_enc (index 2) from defect features in the node CSV.
                
                defect_label = feat_list[2]
                safe_features = feat_list[0:2] # only confidence and bbox_area
                
                labelsData.append({
                    "node_id": global_id,
                    "defect_label": defect_label
                })
            else:
                safe_features = feat_list
                
            nodesData.append({
                "node_id": global_id,
                "node_type": node_type,
                "features": str(safe_features)
            })

    nodes_df = pd.DataFrame(nodesData)
    labels_df = pd.DataFrame(labelsData)
    
    print(f"  Mapped {len(nodes_df)} total nodes.")
    print(f"  Separated {len(labels_df)} defect labels.")

    print("\n  [2/4] Processing Edges...")
    edgesData = []
    for edge_type in data.edge_types:
        src_type, rel, dst_type = edge_type
        edge_index = data[edge_type].edge_index.numpy()
        
        num_edges = edge_index.shape[1]
        for i in range(num_edges):
            src_local = edge_index[0, i]
            dst_local = edge_index[1, i]
            
            src_global = f"{src_type}_{src_local}"
            dst_global = f"{dst_type}_{dst_local}"
            
            edgesData.append({
                "src_id": src_global,
                "dst_id": dst_global,
                "edge_type": rel
            })

    edges_df = pd.DataFrame(edgesData)
    print(f"  Mapped {len(edges_df)} total edges.")

    # ── VALIDATION ────────────────────────────────────────────────────
    print("\n  [3/4] Validating Graph structure...")
    
    # 1. No Duplicate Edges
    initial_edge_count = len(edges_df)
    edges_df.drop_duplicates(inplace=True)
    deduped_edge_count = len(edges_df)
    if initial_edge_count != deduped_edge_count:
        warnings.warn(f"Found {initial_edge_count - deduped_edge_count} duplicate edges. Dropped.")
    else:
        print("  [PASS] No duplicate edges found.")
        
    # 2. No Isolated Defect Nodes
    all_defect_nodes = set(nodes_df[nodes_df["node_type"] == "defect"]["node_id"])
    
    # Defect nodes appear as sources in belongs_to and spatial_prox_iou,
    # and as destinations in spatial_prox_iou.
    connected_defect_nodes = set()
    for _, row in edges_df.iterrows():
        if row["src_id"].startswith("defect_"):
            connected_defect_nodes.add(row["src_id"])
        if row["dst_id"].startswith("defect_"):
            connected_defect_nodes.add(row["dst_id"])
            
    isolated_defects = all_defect_nodes - connected_defect_nodes
    if len(isolated_defects) > 0:
        raise ValueError(f"FATAL: Found {len(isolated_defects)} isolated defect nodes! Ensure every defect maps to an image.")
    else:
        print("  [PASS] No isolated defect nodes found.")

    # ── SAVE ────────────────────────────────────────────────────────
    print("\n  [4/4] Writing to CSV...")
    nodes_df.to_csv(NODES_CSV, index=False)
    edges_df.to_csv(EDGES_CSV, index=False)
    labels_df.to_csv(LABELS_CSV, index=False)
    
    print(f"  Saved nodes  -> {NODES_CSV}")
    print(f"  Saved edges  -> {EDGES_CSV}")
    print(f"  Saved labels -> {LABELS_CSV}")
    print("=" * 65)

if __name__ == "__main__":
    export_csvs()
