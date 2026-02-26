"""
Graph Construction Visualization — Screw Category
===================================================
VISUALIZATION ONLY. Reads from FINAL_PROJECT_OUTPUT/ — nothing modified.
Output: report_assets/graph_construction_screw.png
"""

import os, ast
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

np.random.seed(0)

BASE   = r"f:\Capstone_DefectDetection\FINAL_PROJECT_OUTPUT"
GRAPHS = os.path.join(BASE, "graphs")
DATA   = os.path.join(BASE, "data_samples")
OUT    = os.path.join(BASE, "report_assets")

# ── 1. Load ────────────────────────────────────────────────────────────────────
nodes_df = pd.read_csv(os.path.join(GRAPHS, "nodes.csv"))
edges_df = pd.read_csv(os.path.join(GRAPHS, "edges.csv"))
det      = pd.read_csv(os.path.join(DATA,   "detections_sample.csv"))

# ── 2. Map nodes to categories ────────────────────────────────────────────────
image_cat = det[["image_id","category"]].drop_duplicates("image_id").reset_index(drop=True)
image_cat["image_node"] = ["image_" + str(i) for i in range(len(image_cat))]
img2cat   = dict(zip(image_cat["image_node"], image_cat["category"]))
img2imgid = dict(zip(image_cat["image_node"], image_cat["image_id"]))

# belongs_to: defect → image
belongs = edges_df[edges_df["edge_type"] == "belongs_to"]
def2img = dict(zip(belongs["src_id"], belongs["dst_id"]))
img2defs = {}
for d, i in def2img.items():
    img2defs.setdefault(i, []).append(d)

# ── 3. Find screw defect nodes ────────────────────────────────────────────────
defect_df = nodes_df[nodes_df["node_type"] == "defect"].copy()
defect_df["image_node"] = defect_df["node_id"].map(def2img)
defect_df["category"]   = defect_df["image_node"].map(img2cat)
screw_defs = defect_df[defect_df["category"] == "screw"]["node_id"].tolist()

# Map each defect → batch → machine
i_to_b       = edges_df[edges_df["edge_type"] == "assigned_to"]
img_to_batch  = dict(zip(i_to_b["src_id"], i_to_b["dst_id"]))
b_to_m        = edges_df[edges_df["edge_type"] == "mapped_to"]
batch_to_mach = dict(zip(b_to_m["src_id"], b_to_m["dst_id"]))

def defect_machine(d):
    img   = def2img.get(d)
    batch = img_to_batch.get(img)
    return batch_to_mach.get(batch)

# Group screw defects by machine
from collections import defaultdict
mach_defs  = defaultdict(list)
mach_imgs  = defaultdict(set)
for d in screw_defs:
    m = defect_machine(d)
    if m:
        mach_defs[m].append(d)
        mach_imgs[m].add(def2img.get(d))

# Pick the machine with the most screw defects
machine_node = max(mach_defs, key=lambda m: len(mach_defs[m]))
all_mach_defs = mach_defs[machine_node]

# Select exactly 6 defects; pick from at most 2 images for visual clarity
img_groups = defaultdict(list)
for d in all_mach_defs:
    img_groups[def2img.get(d)].append(d)

# Take top-2 images by defect count, gather their defects
sorted_imgs = sorted(img_groups.items(), key=lambda x: -len(x[1]))
target_defs = []
chosen_imgs = []
for img, defs in sorted_imgs:
    if len(target_defs) >= 7:
        break
    take = defs[: 7 - len(target_defs)]
    target_defs.extend(take)
    chosen_imgs.append(img)

# Primary image = first (most defects)
target_img  = chosen_imgs[0]
extra_imgs  = chosen_imgs[1:]   # may be empty

print(f"Machine node : {machine_node}")
print(f"Primary image: {target_img}  ({img2imgid.get(target_img, '')})")
print(f"Extra images : {extra_imgs}")
print(f"Defect nodes : {target_defs}  (total {len(target_defs)})")

batch_node = img_to_batch.get(target_img)
print(f"Batch node   : {batch_node}")


# ── 5. Spatial edges between selected defects ─────────────────────────────────
def_set = set(target_defs)
spatial = edges_df[
    edges_df["edge_type"].isin({"semantic_spatial", "weak_spatial"}) &
    edges_df["src_id"].isin(def_set) &
    edges_df["dst_id"].isin(def_set)
].copy()
print(f"Spatial edges among defects: {len(spatial)}")

# ── 6. Build DiGraph ───────────────────────────────────────────────────────────
G = nx.DiGraph()

# Nodes with type metadata
for d in target_defs:
    G.add_node(d, ntype="defect")
G.add_node(target_img,  ntype="image")
if machine_node:
    G.add_node(machine_node, ntype="machine")

# defect → image  (belongs_to)
for d in target_defs:
    G.add_edge(d, target_img, label="belongs_to", etype="belongs_to")

# image → machine  (simplified path for PPT clarity)
if machine_node:
    G.add_edge(target_img, machine_node, label="produced_by", etype="produced_by")

# defect ↔ defect  (spatial, undirected semantics — add both dirs)
for _, row in spatial.iterrows():
    if row["src_id"] in def_set and row["dst_id"] in def_set:
        G.add_edge(row["src_id"], row["dst_id"],
                   label=row["edge_type"].replace("_spatial","_sp"),
                   etype=row["edge_type"])

# ── 7. LAYOUT ─────────────────────────────────────────────────────────────────
# Manual hierarchical layout:
#   Row 0 (top)   : machine node  (centre)
#   Row 1 (middle): image node    (centre)
#   Row 2 (bottom): defect nodes  (spread evenly)

n_defs = len(target_defs)
def_xs = np.linspace(-n_defs * 0.55, n_defs * 0.55, n_defs)

pos = {}
for i, d in enumerate(target_defs):
    pos[d] = (def_xs[i], 0.0)
pos[target_img] = (0.0, 1.8)
if machine_node:
    pos[machine_node] = (0.0, 3.4)

# ── 8. DRAW ────────────────────────────────────────────────────────────────────
DARK_BG  = "#0d1117"
CARD_BG  = "#111827"

# Node colors / sizes by type
color_map = {d: "#FFD700" for d in target_defs}
color_map[target_img] = "#3B82F6"
if machine_node:
    color_map[machine_node] = "#EF4444"

size_map = {d: 1800 for d in target_defs}
size_map[target_img]    = 2600
if machine_node:
    size_map[machine_node] = 2600

# Edge color by type
edge_colors = []
edge_widths = []
for u, v, d in G.edges(data=True):
    et = d.get("etype", "")
    if et == "belongs_to":
        edge_colors.append("#60A5FA")   # light blue
        edge_widths.append(2.0)
    elif et == "produced_by":
        edge_colors.append("#F87171")   # light red
        edge_widths.append(2.5)
    elif et == "semantic_spatial":
        edge_colors.append("#34D399")   # teal/green
        edge_widths.append(1.8)
    else:
        edge_colors.append("#FB923C")   # orange
        edge_widths.append(1.4)

fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(CARD_BG)

node_list   = list(G.nodes())
node_colors = [color_map.get(n, "#888") for n in node_list]
node_sizes  = [size_map.get(n, 1200) for n in node_list]

# Draw edges (with curved arcs so overlaps are visible)
nx.draw_networkx_edges(
    G, pos, ax=ax,
    edge_color=edge_colors,
    width=edge_widths,
    arrows=True,
    arrowsize=20,
    arrowstyle="-|>",
    connectionstyle="arc3,rad=0.12",
    min_source_margin=22,
    min_target_margin=22,
)

# Draw nodes
nx.draw_networkx_nodes(
    G, pos, ax=ax,
    nodelist=node_list,
    node_color=node_colors,
    node_size=node_sizes,
    edgecolors="#ffffff",
    linewidths=1.8,
    alpha=0.97
)

# ── Node Labels ────────────────────────────────────────────────────────────────
# Short readable labels
def short(nid):
    if nid.startswith("defect_"):   return "D" + nid.split("_")[1]
    if nid.startswith("image_"):    return "IMG\n" + nid.split("_")[1]
    if nid.startswith("pseudo_machine_"): return "Machine\n" + nid.split("_")[-1]
    return nid

node_labels = {n: short(n) for n in G.nodes()}
nx.draw_networkx_labels(
    G, pos, labels=node_labels, ax=ax,
    font_size=9, font_color="#111111", font_weight="bold"
)

# ── Edge Labels ────────────────────────────────────────────────────────────────
edge_labels = {(u, v): d["label"] for u, v, d in G.edges(data=True)}
nx.draw_networkx_edge_labels(
    G, pos, edge_labels=edge_labels, ax=ax,
    font_size=7.5, font_color="#e2e8f0",
    bbox=dict(boxstyle="round,pad=0.2", fc="#1e293b", ec="none", alpha=0.75),
    label_pos=0.38,
    rotate=False
)

# ── Role annotations (above nodes) ────────────────────────────────────────────
role_text = {
    target_img:    ("Image Node", "#3B82F6"),
}
if machine_node:
    role_text[machine_node] = ("Machine Node", "#EF4444")
for d in target_defs:
    role_text[d] = ("Defect Node", "#FFD700")

for nid, (role, col) in role_text.items():
    x, y = pos[nid]
    offset = 0.30 if nid in def_set else 0.38
    ax.text(x, y + offset, role,
            ha="center", va="bottom", fontsize=7.5,
            color=col, fontweight="bold", alpha=0.85)

# ── Legend ──────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor="#FFD700", edgecolor="white", label="Defect Node"),
    mpatches.Patch(facecolor="#3B82F6", edgecolor="white", label="Image Node"),
    mpatches.Patch(facecolor="#EF4444", edgecolor="white", label="Machine Node"),
    mpatches.Patch(facecolor="#60A5FA", label="belongs_to (defect → image)"),
    mpatches.Patch(facecolor="#F87171", label="produced_by (image → machine)"),
    mpatches.Patch(facecolor="#34D399", label="semantic_spatial (defect ↔ defect)"),
    mpatches.Patch(facecolor="#FB923C", label="weak_spatial (defect ↔ defect)"),
]
ax.legend(handles=legend_items, loc="lower left", fontsize=9,
          facecolor="#1e293b", labelcolor="white", edgecolor="#334155",
          framealpha=0.95, title="Graph Construction Legend",
          title_fontsize=9)

# ── Title ──────────────────────────────────────────────────────────────────────
img_id_str = img2imgid.get(target_img, target_img)
ax.set_title(
    f"Graph Construction  —  Screw Category\n"
    f"Image: {img_id_str}   |   "
    f"{len(target_defs)} Defect Nodes  ·  1 Image Node  ·  1 Machine Node  ·  "
    f"{G.number_of_edges()} Edges",
    fontsize=13, fontweight="bold", color="white", pad=14
)
ax.axis("off")

# Extend y-axis slightly so top labels aren't clipped
ax.set_ylim(-0.7, 4.1)

fig.tight_layout()
out_path = os.path.join(OUT, "graph_construction_screw.png")
fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=DARK_BG)
plt.close(fig)
print(f"\n[OK] Saved: {out_path}  ({os.path.getsize(out_path)//1024} KB)")
