"""
Screw Defect Subgraph — Edge-Visibility Fix (VISUAL ONLY)
==========================================================
Reads ONLY from FINAL_PROJECT_OUTPUT/ — no model or data touched.
Outputs: report_assets/screw_defect_subgraph_edges_visible.png
"""

import os, ast, collections
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = r"f:\Capstone_DefectDetection\FINAL_PROJECT_OUTPUT"
GRAPHS = os.path.join(BASE, "graphs")
DATA   = os.path.join(BASE, "data_samples")
OUT    = os.path.join(BASE, "report_assets")

TARGET_CAT    = "screw"
SPATIAL_TYPES = {"semantic_spatial", "weak_spatial"}

# ── 1. Load ────────────────────────────────────────────────────────────────────
nodes_df = pd.read_csv(os.path.join(GRAPHS, "nodes.csv"))
edges_df = pd.read_csv(os.path.join(GRAPHS, "edges.csv"))
det      = pd.read_csv(os.path.join(DATA,   "detections_sample.csv"))

# ── 2. Category mapping ────────────────────────────────────────────────────────
image_cat = det[["image_id","category"]].drop_duplicates("image_id").reset_index(drop=True)
image_cat["image_node"] = ["image_" + str(i) for i in range(len(image_cat))]
img2cat   = dict(zip(image_cat["image_node"], image_cat["category"]))

belongs   = edges_df[edges_df["edge_type"] == "belongs_to"]
def2img   = dict(zip(belongs["src_id"], belongs["dst_id"]))

defect_df = nodes_df[nodes_df["node_type"] == "defect"].copy()
defect_df["image_node"] = defect_df["node_id"].map(def2img)
defect_df["category"]   = defect_df["image_node"].map(img2cat)

# ── 3. Screw nodes ─────────────────────────────────────────────────────────────
screw_df  = defect_df[defect_df["category"] == TARGET_CAT].copy()
screw_ids = set(screw_df["node_id"].tolist())
print(f"Screw defect nodes: {len(screw_ids)}")

# ── 4. Spatial edges ───────────────────────────────────────────────────────────
spatial = edges_df[
    edges_df["edge_type"].isin(SPATIAL_TYPES) &
    edges_df["src_id"].isin(screw_ids) &
    edges_df["dst_id"].isin(screw_ids)
].copy()
print(f"Spatial edges: {len(spatial)}  {spatial['edge_type'].value_counts().to_dict()}")

# ── 5. Build Graph ─────────────────────────────────────────────────────────────
G = nx.Graph()
G.add_nodes_from(screw_ids)
for _, row in spatial.iterrows():
    # allow only one edge per pair (last one wins but type is stored)
    G.add_edge(row["src_id"], row["dst_id"], edge_type=row["edge_type"])

edge_nodes = set(u for u,v in G.edges()) | set(v for u,v in G.edges())
iso_nodes  = set(G.nodes()) - edge_nodes

sem_edges = [(u,v) for u,v,d in G.edges(data=True) if d["edge_type"]=="semantic_spatial"]
wea_edges = [(u,v) for u,v,d in G.edges(data=True) if d["edge_type"]=="weak_spatial"]

print(f"Edge nodes: {len(edge_nodes)}  |  Isolated: {len(iso_nodes)}")
print(f"semantic_spatial: {len(sem_edges)}  |  weak_spatial: {len(wea_edges)}")

# ── 6. LAYOUT ──────────────────────────────────────────────────────────────────
# Strategy: circular layout per connected component (makes edges unmissable),
# then spread components across a grid. Isolated nodes go to a background ring.

components = list(nx.connected_components(G))
# Sort: largest first
components.sort(key=len, reverse=True)

pos = {}
DARK_BG = "#0d1117"
CARD_BG = "#161b22"

# Grid placement: pack components into a 2-column grid
col_gap, row_gap = 3.5, 3.0
max_cols = 3
col, row = 0, 0

for comp in components:
    comp = list(comp)
    sub  = G.subgraph(comp)

    if len(comp) == 1:
        # isolated — place in a background scatter band later
        continue

    if len(comp) == 2:
        # just two nodes: place side by side
        cx = col * col_gap
        cy = -row * row_gap
        pos[comp[0]] = (cx - 0.4, cy)
        pos[comp[1]] = (cx + 0.4, cy)
    else:
        # circular layout for the component
        circ = nx.circular_layout(sub, scale=min(0.8, 0.15 * len(comp)))
        cx = col * col_gap
        cy = -row * row_gap
        for n, (x, y) in circ.items():
            pos[n] = (cx + x, cy + y)

    col += 1
    if col >= max_cols:
        col = 0
        row += 1

# Place isolated nodes in a uniform grid below all components
iso_list = sorted(iso_nodes)
iso_start_y = -(row + 1) * row_gap - 0.5
iso_cols = 12
for i, nid in enumerate(iso_list):
    ix = (i % iso_cols) * (col_gap / iso_cols) * 2.5
    iy = iso_start_y - (i // iso_cols) * 0.9
    pos[nid] = (ix, iy)

# ── 7. DRAW ────────────────────────────────────────────────────────────────────
# Colors
SEM_COL  = "#00FFFF"   # bright cyan  for semantic_spatial
WEA_COL  = "#FF8C00"   # bright orange for weak_spatial
CON_COL  = "#FFD700"   # gold  — connected nodes
CON_EDGE = "#FFF176"   # node border
ISO_COL  = "#4A6FA5"   # muted blue — isolated
ISO_EDGE = "#6B8CBE"

all_x = [p[0] for p in pos.values()]
all_y = [p[1] for p in pos.values()]
w = max(all_x) - min(all_x) + 2.0
h = max(all_y) - min(all_y) + 2.0
aspect = w / max(h, 0.1)
fig_w = min(20, max(14, aspect * 10))
fig_h = min(20, max(10, fig_w / aspect))

fig, ax = plt.subplots(figsize=(fig_w, fig_h))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(CARD_BG)

# — Draw isolated nodes first (background, faint) —
nx.draw_networkx_nodes(
    G, pos, nodelist=iso_list, ax=ax,
    node_color=ISO_COL, node_size=120,
    edgecolors=ISO_EDGE, linewidths=0.8, alpha=0.35
)

# — Draw edges (above iso nodes, below connected nodes) —
# weak_spatial first (under semantic)
nx.draw_networkx_edges(
    G, pos, edgelist=wea_edges, ax=ax,
    edge_color=WEA_COL, width=2.5, alpha=0.92,
    style="dashed", connectionstyle="arc3,rad=0.08"
)
# semantic_spatial on top
nx.draw_networkx_edges(
    G, pos, edgelist=sem_edges, ax=ax,
    edge_color=SEM_COL, width=3.5, alpha=0.95,
    style="solid", connectionstyle="arc3,rad=0.0"
)

# — Draw connected nodes (on top of edges) —
nx.draw_networkx_nodes(
    G, pos, nodelist=list(edge_nodes), ax=ax,
    node_color=CON_COL, node_size=320,
    edgecolors=CON_EDGE, linewidths=2.2, alpha=0.97
)

# — Labels only for connected nodes —
labels = {n: n.replace("defect_", "#") for n in edge_nodes}
nx.draw_networkx_labels(
    G, pos, labels=labels, ax=ax,
    font_size=7, font_color="#0d1117", font_weight="bold"
)

# ── 8. LEGEND ──────────────────────────────────────────────────────────────────
sem_line = mlines.Line2D([], [], color=SEM_COL, linewidth=3.5,
                         label=f"semantic_spatial  ({len(sem_edges)} edges)")
wea_line = mlines.Line2D([], [], color=WEA_COL, linewidth=2.5, linestyle="--",
                         label=f"weak_spatial  ({len(wea_edges)} edges)")
con_patch = mpatches.Patch(facecolor=CON_COL, edgecolor=CON_EDGE, linewidth=1.5,
                            label=f"Connected defect node  ({len(edge_nodes)})")
iso_patch = mpatches.Patch(facecolor=ISO_COL, edgecolor=ISO_EDGE, linewidth=0.8,
                            alpha=0.55,
                            label=f"Isolated defect node  ({len(iso_nodes)})")

ax.legend(handles=[sem_line, wea_line, con_patch, iso_patch],
          loc="upper right", fontsize=10,
          facecolor="#21262d", labelcolor="white",
          edgecolor="#58a6ff", framealpha=0.93,
          title="Screw Subgraph Legend",
          title_fontsize=10)

# ── 9. TITLE & ANNOTATIONS ────────────────────────────────────────────────────
ax.set_title(
    "Screw Defect Subgraph  —  Semantic & Spatial Edge Visibility Fix\n"
    f"{G.number_of_nodes()} nodes  |  {G.number_of_edges()} spatial edges  |  "
    f"Layout: Circular per component + Grid for isolates",
    fontsize=13, fontweight="bold", color="white", pad=14
)

# Annotate each multi-node connected component
done_comps = [c for c in components if len(c) > 1]
for comp in done_comps:
    comp_nodes = list(comp)
    cx = np.mean([pos[n][0] for n in comp_nodes])
    cy = np.max( [pos[n][1] for n in comp_nodes]) + 0.35
    n_sem = sum(1 for u,v in sem_edges if u in comp and v in comp)
    n_wea = sum(1 for u,v in wea_edges if u in comp and v in comp)
    label = f"{len(comp_nodes)}n"
    if n_sem: label += f"  {n_sem}sem"
    if n_wea: label += f"  {n_wea}wk"
    ax.text(cx, cy, label, ha="center", va="bottom",
            fontsize=7, color="#aaaacc", style="italic")

ax.axis("off")
fig.tight_layout(pad=1.0)

# ── 10. SAVE ──────────────────────────────────────────────────────────────────
out_path = os.path.join(OUT, "screw_defect_subgraph_edges_visible.png")
fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=DARK_BG)
plt.close(fig)
print(f"\n[OK] Saved: {out_path}  ({os.path.getsize(out_path)//1024} KB)")
