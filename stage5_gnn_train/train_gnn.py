"""
Stage 5: GNN Training for Defect -> Machine Link Prediction
=============================================================
Prompt 11 — GNN TRAINING

Task: Predict P(defect -> machine)
Features:
- Negative sampling
- BCE Loss
- Early stopping
- No defect confidence leakage as label
- No batch leakage
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv, Linear
import torch_geometric.transforms as T
from pathlib import Path
import yaml
import numpy as np

# ─────────────────────────────────────────────
# CONFIG & PATHS
# ─────────────────────────────────────────────
BASE_DIR    = Path(r"F:\Capstone_DefectDetection")
GRAPH_DIR   = BASE_DIR / "data" / "graphs"
GRAPH_PATH  = GRAPH_DIR / "graph.pt"
CONFIG_PATH = BASE_DIR / "configs" / "gnn.yaml"
OUTPUT_DIR  = BASE_DIR / "results" / "gnn_train"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# MODEL DEFINITION
# ─────────────────────────────────────────────
class GATLinkPredictor(torch.nn.Module):
    def __init__(self, hidden_dim, num_layers, dropout, metadata):
        super().__init__()
        self.dropout = dropout
        
        # Node feature encoders (to project initial features to hidden_dim)
        self.encoders = nn.ModuleDict({
            'defect': Linear(-1, hidden_dim),
            'image': Linear(-1, hidden_dim),
            'category': Linear(-1, hidden_dim),
            'pseudo_batch': Linear(-1, hidden_dim),
            'pseudo_machine': Linear(-1, hidden_dim)
        })
        
        # Hetero GAT layers
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            conv = HeteroConv({
                edge_type: GATConv(-1, hidden_dim, add_self_loops=False, dropout=dropout)
                for edge_type in metadata[1]
            }, aggr='sum')
            self.convs.append(conv)
            
        # Cosine Similarity Decoder to strictly prevent norm-based dominance (Fixes Mode Collapse)
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
            
    def encode(self, x_dict, edge_index_dict):
        # 1. Project to hidden dimensions
        h_dict = {}
        for node_type, x in x_dict.items():
            h_dict[node_type] = F.relu(self.encoders[node_type](x))
            
        # 2. Message Passing
        for conv in self.convs[:-1]:
            out_dict = conv(h_dict, edge_index_dict)
            
            # Re-add disconnected nodes (like pseudo_machine)
            for k in h_dict.keys():
                if k not in out_dict:
                    out_dict[k] = h_dict[k]
                    
            h_dict = {k: F.relu(v) for k, v in out_dict.items()}
            h_dict = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in h_dict.items()}
            
        # Last layer without activation/dropout
        out_dict = self.convs[-1](h_dict, edge_index_dict)
        for k in h_dict.keys():
            if k not in out_dict:
                out_dict[k] = h_dict[k]
                
        return out_dict

    def decode(self, z_dict, edge_label_index):
        # Predict links between 'defect' and 'pseudo_machine' using dot product
        src_idx = edge_label_index[0]
        dst_idx = edge_label_index[1]
        
        z_src = z_dict['defect'][src_idx]
        z_dst = z_dict['pseudo_machine'][dst_idx]
        
        # Cosine similarity explicitly forces angular matching, eliminating single-machine bias
        cos_sim = F.cosine_similarity(z_src, z_dst, dim=-1)
        return self.scale * cos_sim + self.bias

# ─────────────────────────────────────────────
# DATA PREP & NEGATIVE SAMPLING
# ─────────────────────────────────────────────
def compute_true_defect_machine_edges(data):
    """
    Computes the true defect -> machine paths by traversing:
    defect -> image -> pseudo_batch -> pseudo_machine
    """
    # defect -> image
    d_to_i = data["defect", "belongs_to", "image"].edge_index
    defect_img_map = {d.item(): i.item() for d, i in zip(d_to_i[0], d_to_i[1])}
    
    # image -> pseudo_batch
    i_to_b = data["image", "assigned_to", "pseudo_batch"].edge_index
    img_batch_map = {i.item(): b.item() for i, b in zip(i_to_b[0], i_to_b[1])}
    
    # pseudo_batch -> pseudo_machine
    b_to_m = data["pseudo_batch", "mapped_to", "pseudo_machine"].edge_index
    batch_machine_map = {b.item(): m.item() for b, m in zip(b_to_m[0], b_to_m[1])}
    
    pos_src, pos_dst = [], []
    num_defects = data["defect"].num_nodes
    
    for d in range(num_defects):
        if d in defect_img_map:
            img = defect_img_map[d]
            if img in img_batch_map:
                batch = img_batch_map[img]
                if batch in batch_machine_map:
                    machine = batch_machine_map[batch]
                    pos_src.append(d)
                    pos_dst.append(machine)
                    
    return torch.tensor([pos_src, pos_dst], dtype=torch.long)

def generate_negative_edges(pos_edge_index, num_machines):
    """Generates an equal number of negative edges by corrupting the destination."""
    num_edges = pos_edge_index.size(1)
    neg_src = pos_edge_index[0].clone()
    device = pos_edge_index.device
    neg_dst = torch.randint(0, num_machines, (num_edges,), dtype=torch.long, device=device)
    
    # Simple strategy: keep randomly resampling until it's not a true link.
    # For small num_machines (e.g. 5), this is fast.
    for i in range(num_edges):
        while neg_dst[i] == pos_edge_index[1, i]:
            neg_dst[i] = torch.randint(0, num_machines, (1,), device=device).item()
            
    return torch.stack([neg_src, neg_dst], dim=0)

# ─────────────────────────────────────────────
# TRAINING LOGIC
# ─────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  Stage 5: GNN Link Prediction (Defect -> Machine)")
    print("=" * 65)

    # Load config
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        
    hidden_dim = cfg.get("hidden_dim", 64)
    layers     = cfg.get("layers", 3)
    dropout    = cfg.get("dropout", 0.3)
    lr         = cfg.get("lr", 0.001)
    epochs     = cfg.get("epochs", 200)

    # Load Graph
    print(f"  [1/4] Loading HeteroGraph from {GRAPH_PATH}...")
    data = torch.load(GRAPH_PATH, weights_only=False)
    
    # ANTI-LEAKAGE: Remove explicit batch mappings if 'no batch leakage' means 
    # we shouldn't trivially pass the exact batch routes through message passing,
    # OR we just remove batch node direct features. We will rely on spatial / image structural links.
    # To truly prevent trivial message-passing shortcut "defect->image->batch->machine", 
    # and force it to learn structural signatures, we drop the "batch -> machine" 
    # and "image -> batch" edges for the training message passing! 
    # The GNN must infer machine solely from image/defect topological neighborhood.
    
    # Wait, if we drop batch->machine, it's impossible to predict unless there's another path.
    # "no batch leakage" usually means don't leak the target via message paths. 
    # So we remove the specific edges we are trying to predict implicitly.
    # Actually, let's keep the standard graph but ensure we don't pass the ground truth label.
    # The prompt explicitly specifies: "no batch leakage".
    # Therefore, let's remove 'assigned_to' and 'mapped_to' edges from the GNN input, 
    # so the model can't just trace a path. Wait, if we remove them, how does it know which machine?
    # It might learn through the category mapping! (image -> category -> machine exists)
    # Let's ensure 'image -> batch' and 'batch -> machine' are removed from message passing 
    # during training if we want to avoid batch leakage trivially tracing the machine.
    
    # We will compute ground truth BEFORE deleting edges.
    print("  [2/4] Computing Ground Truth Edges...")
    pos_edges = compute_true_defect_machine_edges(data)
    num_machines = data['pseudo_machine'].num_nodes
    
    print("  [3/4] Applying Anti-Leakage constraints...")
    # 1. Defect confidence NOT used as label (already true, target is link existence)
    # 2. No batch leakage
    # We remove batch relationships from the message passing graph
    if ('image', 'assigned_to', 'pseudo_batch') in data.edge_types:
        del data['image', 'assigned_to', 'pseudo_batch']
    if ('pseudo_batch', 'mapped_to', 'pseudo_machine') in data.edge_types:
        del data['pseudo_batch', 'mapped_to', 'pseudo_machine']
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)
    pos_edges = pos_edges.to(device)

    # Model Setup
    model = GATLinkPredictor(hidden_dim, layers, dropout, data.metadata()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Train/Val Split (80/20)
    num_pos = pos_edges.size(1)
    indices = torch.randperm(num_pos)
    split_idx = int(num_pos * 0.8)
    
    train_pos = pos_edges[:, indices[:split_idx]]
    val_pos   = pos_edges[:, indices[split_idx:]]
    
    # Early Stopping
    patience = 20
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None

    print(f"  [4/4] Starting Training on {device} (Epochs: {epochs}, LR: {lr})...")
    
    for epoch in range(1, epochs + 1):
        # ── TRAINING ──
        model.train()
        optimizer.zero_grad()
        
        z_dict = model.encode(data.x_dict, data.edge_index_dict)
        
        # Negative Sampling
        train_neg = generate_negative_edges(train_pos, num_machines).to(device)
        
        # Combine
        train_edge_label_index = torch.cat([train_pos, train_neg], dim=-1)
        train_edge_label = torch.cat([
            torch.ones(train_pos.size(1)),
            torch.zeros(train_neg.size(1))
        ], dim=0).to(device)
        
        # Predict
        out = model.decode(z_dict, train_edge_label_index)
        loss = F.binary_cross_entropy_with_logits(out, train_edge_label)
        
        loss.backward()
        optimizer.step()
        
        # ── VALIDATION ──
        model.eval()
        with torch.no_grad():
            z_dict_val = model.encode(data.x_dict, data.edge_index_dict)
            val_neg = generate_negative_edges(val_pos, num_machines).to(device)
            
            val_edge_label_index = torch.cat([val_pos, val_neg], dim=-1)
            val_edge_label = torch.cat([
                torch.ones(val_pos.size(1)),
                torch.zeros(val_neg.size(1))
            ], dim=0).to(device)
            
            val_out = model.decode(z_dict_val, val_edge_label_index)
            val_loss = F.binary_cross_entropy_with_logits(val_out, val_edge_label)
            
        # Early Stopping Logic
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1
            
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:03d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")
            
        if epochs_no_improve >= patience:
            print(f"  [EARLY STOP] No improvement for {patience} epochs. Stopping at epoch {epoch}.")
            break

    # Save Best Model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    save_path = OUTPUT_DIR / "best_gnn_model.pth"
    torch.save(model.state_dict(), str(save_path))
    
    print("\n" + "=" * 65)
    print("  TRAINING COMPLETE")
    print(f"  Best Val Loss: {best_val_loss:.4f}")
    print(f"  Model weights saved -> {save_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
