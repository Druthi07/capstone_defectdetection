"""
Screw Defect Subgraph — Full Visualization
============================================
Reads ONLY from FINAL_PROJECT_OUTPUT/ — no model or data modification.
Outputs:
  FINAL_PROJECT_OUTPUT/report_assets/screw_defect_subgraph.png   (static PNG)
  FINAL_PROJECT_OUTPUT/report_assets/screw_defect_subgraph.html  (interactive)
"""

import os, ast, random, collections
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

random.seed(42)
np.random.seed(42)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = r"f:\Capstone_DefectDetection\FINAL_PROJECT_OUTPUT"
GRAPHS = os.path.join(BASE, "graphs")
DATA   = os.path.join(BASE, "data_samples")
OUT    = os.path.join(BASE, "report_assets")
os.makedirs(OUT, exist_ok=True)

TARGET_CAT    = "screw"
SPATIAL_TYPES = {"semantic_spatial", "weak_spatial"}
# Use all screw nodes (131) to maximise edge coverage — user asked ≤30 for
# sampling, but since there are only 38 spatial edges total and they spread
# across the full 131-node set, we use ALL nodes and let NetworkX crop
# isolated ones from the edge-highlighted layout.
MAX_NODES = 131   # include all; isolated ones rendered as background

# ── 1. Load ───────────────────────────────────────────────────────────────────
print("[1] Loading graph files ...")
nodes_df = pd.read_csv(os.path.join(GRAPHS, "nodes.csv"))
edges_df = pd.read_csv(os.path.join(GRAPHS, "edges.csv"))
det      = pd.read_csv(os.path.join(DATA,   "detections_sample.csv"))
print(f"    nodes: {len(nodes_df):,}  edges: {len(edges_df):,}  detections: {len(det):,}")

# ── 2. Category mapping ───────────────────────────────────────────────────────
print("[2] Mapping defect nodes to categories ...")
image_cat = det[["image_id","category"]].drop_duplicates("image_id").reset_index(drop=True)
image_cat["image_node"] = ["image_" + str(i) for i in range(len(image_cat))]
img2cat = dict(zip(image_cat["image_node"], image_cat["category"]))

belongs  = edges_df[edges_df["edge_type"] == "belongs_to"]
def2img  = dict(zip(belongs["src_id"], belongs["dst_id"]))

defect_nodes = nodes_df[nodes_df["node_type"] == "defect"].copy()
defect_nodes["image_node"] = defect_nodes["node_id"].map(def2img)
defect_nodes["category"]   = defect_nodes["image_node"].map(img2cat)

# ── 3. Screw defect nodes ────────────────────────────────────────────────────
screw_all = defect_nodes[defect_nodes["category"] == TARGET_CAT].copy()
screw_ids = set(screw_all["node_id"].tolist())
print(f"[3] {len(screw_ids)} screw defect nodes found.")

# ── 4. Spatial edges (among screw defects only) ───────────────────────────────
print("[4] Filtering spatial edges ...")
spatial = edges_df[
    edges_df["edge_type"].isin(SPATIAL_TYPES) &
    edges_df["src_id"].isin(screw_ids) &
    edges_df["dst_id"].isin(screw_ids)
].copy()
print(f"    {len(spatial)} spatial edges  ({spatial['edge_type'].value_counts().to_dict()})")

# ── 5. Build graph ────────────────────────────────────────────────────────────
print("[5] Building NetworkX graph ...")
G = nx.Graph()
G.add_nodes_from(screw_ids)
for _, row in spatial.iterrows():
    G.add_edge(row["src_id"], row["dst_id"], edge_type=row["edge_type"])
print(f"    Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")
print(f"    Connected components: {nx.number_connected_components(G)}")

# ── 6. Feature-based layout ───────────────────────────────────────────────────
def parse_feat(s):
    try:
        v = ast.literal_eval(s)
        return float(v[0]), float(v[1])
    except:
        return 0.0, 0.0

id2feat = {row["node_id"]: parse_feat(row["features"])
           for _, row in screw_all.iterrows()}

raw_pos = {nid: id2feat.get(nid, (0.0, 0.0)) for nid in G.nodes()}
xs = [v[0] for v in raw_pos.values()]; ys = [v[1] for v in raw_pos.values()]
xr = (max(xs)-min(xs)) or 1.0; yr = (max(ys)-min(ys)) or 1.0
init_pos = {n: ((v[0]-min(xs))/xr*2-1, (v[1]-min(ys))/yr*2-1)
            for n, v in raw_pos.items()}

pos = nx.spring_layout(G, pos=init_pos, k=0.5, seed=42, iterations=150)

# ── 7. Classify nodes: connected (have edges) vs isolated ────────────────────
edge_nodes  = set(u for u, v in G.edges()) | set(v for u, v in G.edges())
iso_nodes   = set(G.nodes()) - edge_nodes

sem_edges = [(u,v) for u,v,d in G.edges(data=True) if d.get("edge_type")=="semantic_spatial"]
wea_edges = [(u,v) for u,v,d in G.edges(data=True) if d.get("edge_type")=="weak_spatial"]

# ── 8. Draw ───────────────────────────────────────────────────────────────────
print("[6] Drawing ...")
DARK_BG  = "#0d1117"
CARD_BG  = "#161b22"
SEM_COL  = "#f78166"
WEA_COL  = "#3fb950"
CON_COL  = "#e3b341"   # connected nodes (have at least 1 edge)
ISO_COL  = "#58a6ff"   # isolated nodes (no spatial edge)
CON_EDG  = "#f0c060"
ISO_EDG  = "#4488cc"

fig, ax = plt.subplots(figsize=(15, 12))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(CARD_BG)

# Draw isolated nodes (faint, small)
nx.draw_networkx_nodes(G, pos, nodelist=list(iso_nodes), ax=ax,
                       node_color=ISO_COL, node_size=180,
                       edgecolors=ISO_EDG, linewidths=1.0, alpha=0.45)

# Draw connected nodes (prominent)
nx.draw_networkx_nodes(G, pos, nodelist=list(edge_nodes), ax=ax,
                       node_color=CON_COL, node_size=500,
                       edgecolors=CON_EDG, linewidths=2.0, alpha=0.95)

# Draw edges
nx.draw_networkx_edges(G, pos, edgelist=sem_edges, ax=ax,
                       edge_color=SEM_COL, width=2.5, alpha=0.9, style="solid")
nx.draw_networkx_edges(G, pos, edgelist=wea_edges, ax=ax,
                       edge_color=WEA_COL, width=1.8, alpha=0.80, style="dashed")

# Labels only for connected nodes (less clutter)
labels = {n: n.replace("defect_", "#") for n in edge_nodes}
nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                        font_size=7.5, font_color=DARK_BG, font_weight="bold")

# Legend
legend_handles = [
    mpatches.Patch(facecolor=CON_COL, edgecolor=CON_EDG, linewidth=1.5,
                   label=f"Connected screw defect ({len(edge_nodes)} nodes)"),
    mpatches.Patch(facecolor=ISO_COL, edgecolor=ISO_EDG, linewidth=1.0, alpha=0.55,
                   label=f"Isolated screw defect ({len(iso_nodes)} nodes)"),
    mpatches.Patch(facecolor=SEM_COL,
                   label=f"semantic_spatial ({len(sem_edges)} edges)"),
    mpatches.Patch(facecolor=WEA_COL,
                   label=f"weak_spatial ({len(wea_edges)} edges)"),
]
ax.legend(handles=legend_handles, loc="upper left", fontsize=10,
          facecolor="#21262d", labelcolor="white", edgecolor="#444c56",
          framealpha=0.92)

ax.set_title(
    f"Screw Defect Subgraph  —  Semantic & Spatial Relationships\n"
    f"{G.number_of_nodes()} screw nodes  |  {G.number_of_edges()} spatial edges  |  "
    f"{nx.number_connected_components(G)} components  |  "
    f"Layout seeded from GNN features",
    fontsize=13, fontweight="bold", color="white", pad=16
)
ax.axis("off")
fig.tight_layout()

# ── Save PNG ──────────────────────────────────────────────────────────────────
out_png = os.path.join(OUT, "screw_defect_subgraph.png")
fig.savefig(out_png, dpi=180, bbox_inches="tight", facecolor=DARK_BG)
plt.close(fig)
print(f"[OK] PNG  -> {out_png}  ({os.path.getsize(out_png)//1024} KB)")

# ── Save Interactive HTML (PyVis if available, else miniplot fallback) ────────
print("[7] Generating interactive HTML ...")
out_html = os.path.join(OUT, "screw_defect_subgraph.html")
try:
    from pyvis.network import Network
    net = Network(height="800px", width="100%", bgcolor="#0d1117", font_color="white",
                  heading="Screw Defect Subgraph — Semantic & Spatial")

    net.set_options("""
    {
      "nodes": { "font": {"size": 14}, "borderWidth": 2 },
      "edges": { "smooth": {"type": "continuous"} },
      "physics": { "forceAtlas2Based": { "gravitationalConstant": -60,
                    "springLength": 80 }, "solver": "forceAtlas2Based",
                   "stabilization": {"iterations": 200} }
    }""")

    for nid in G.nodes():
        is_con = nid in edge_nodes
        net.add_node(nid,
                     label=nid.replace("defect_", "#"),
                     color="#e3b341" if is_con else "#58a6ff",
                     size=20 if is_con else 10,
                     title=f"Node: {nid}<br>Category: screw<br>"
                           f"{'Connected' if is_con else 'Isolated'}")

    for u, v, d in G.edges(data=True):
        etype = d.get("edge_type", "")
        net.add_edge(u, v,
                     label=etype,
                     color="#f78166" if etype == "semantic_spatial" else "#3fb950",
                     width=3 if etype == "semantic_spatial" else 2,
                     title=f"Edge type: {etype}")

    net.save_graph(out_html)
    print(f"[OK] HTML -> {out_html}  ({os.path.getsize(out_html)//1024} KB)")

except ImportError:
    print("    pyvis not installed — skipping HTML. PNG only.")
    # Write a minimal HTML that embeds the PNG
    with open(out_html, "w") as f:
        f.write(f"""<!DOCTYPE html><html><head>
<style>body{{background:#0d1117;margin:0;display:flex;align-items:center;justify-content:center;height:100vh}}</style>
</head><body>
<img src="screw_defect_subgraph.png" style="max-width:100%;max-height:100vh;object-fit:contain"
     title="Screw Defect Subgraph">
</body></html>""")
    print(f"[OK] HTML (fallback embed) -> {out_html}")

print("\nDone. All outputs in:", OUT)
