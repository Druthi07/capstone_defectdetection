"""
Visualization Script for Capstone Defect Detection Pipeline
Reads ONLY from FINAL_PROJECT_OUTPUT/ and saves PNGs to FINAL_PROJECT_OUTPUT/report_assets/
"""

import os
import json
import ast
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import matplotlib.colors as mcolors
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE       = r"f:\Capstone_DefectDetection\FINAL_PROJECT_OUTPUT"
RESULTS    = os.path.join(BASE, "results")
GRAPHS     = os.path.join(BASE, "graphs")
DATA       = os.path.join(BASE, "data_samples")
OUT        = os.path.join(BASE, "report_assets")
os.makedirs(OUT, exist_ok=True)

# ── Shared style ───────────────────────────────────────────────────────────────
PALETTE   = ["#5E60CE", "#48CAE4", "#FF6B6B", "#06D6A0", "#FFD166",
             "#E76F51", "#2EC4B6", "#F72585", "#3A86FF", "#8338EC",
             "#FB5607", "#43AA8B", "#577590", "#F3722C", "#90BE6D"]
DARK_BG   = "#1a1a2e"
CARD_BG   = "#16213e"
TEXT_WH   = "#e0e0e0"
ACCENT    = "#5E60CE"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor":   CARD_BG,
    "text.color":       TEXT_WH,
    "axes.labelcolor":  TEXT_WH,
    "xtick.color":      TEXT_WH,
    "ytick.color":      TEXT_WH,
    "axes.edgecolor":   "#444466",
    "grid.color":       "#2a2a4a",
    "font.family":      "DejaVu Sans",
})

def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [OK]  {name}")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. YOLO Training Curves
# ═══════════════════════════════════════════════════════════════════════════════
print("1. YOLO Training Curves …")
yolo = pd.read_csv(os.path.join(RESULTS, "yolo_metrics.csv"))
yolo.columns = [c.strip() for c in yolo.columns]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("YOLOv8 Training Progress", fontsize=18, fontweight="bold",
             color=TEXT_WH, y=1.01)

panels = [
    ("train/box_loss",       "val/box_loss",        "Box Loss",         axes[0,0]),
    ("train/cls_loss",       "val/cls_loss",         "Class Loss",       axes[0,1]),
    ("metrics/mAP50(B)",     "metrics/mAP50-95(B)", "mAP Scores",       axes[1,0]),
    ("metrics/precision(B)", "metrics/recall(B)",   "Precision / Recall", axes[1,1]),
]

line_colors = [PALETTE[0], PALETTE[2]]

for col1, col2, title, ax in panels:
    epx = yolo["epoch"]
    ax.plot(epx, yolo[col1], color=PALETTE[0], lw=2, label=col1.split("/")[-1])
    ax.plot(epx, yolo[col2], color=PALETTE[2], lw=2, linestyle="--", label=col2.split("/")[-1])
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=9, facecolor=CARD_BG, labelcolor=TEXT_WH)
    ax.grid(True, alpha=0.3)

fig.tight_layout()
save(fig, "01_yolo_training_curves.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Category-Wise Defect Counts (RCA)
# ═══════════════════════════════════════════════════════════════════════════════
print("2. Category-Wise Defect Counts …")
rca = pd.read_csv(os.path.join(RESULTS, "rca_report.csv"))

fig, ax = plt.subplots(figsize=(13, 6))
fig.suptitle("Defect Count by Product Category", fontsize=17, fontweight="bold",
             color=TEXT_WH)

cats   = rca["category"]
counts = rca["total_defects"]
colors = PALETTE[:len(cats)]

bars = ax.bar(cats, counts, color=colors, edgecolor="#00000040", linewidth=0.8,
              width=0.65)
for bar, val in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
            str(val), ha="center", va="bottom", fontsize=9, color=TEXT_WH, fontweight="bold")

ax.set_xlabel("Product Category", fontsize=12)
ax.set_ylabel("Total Defects Detected", fontsize=12)
ax.set_xticks(range(len(cats)))
ax.set_xticklabels(cats, rotation=35, ha="right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "02_defect_counts_by_category.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Detection Confidence Distribution (box-plot per category)
# ═══════════════════════════════════════════════════════════════════════════════
print("3. Confidence Distribution …")
det = pd.read_csv(os.path.join(DATA, "detections_sample.csv"))

fig, ax = plt.subplots(figsize=(14, 6))
fig.suptitle("YOLO Detection Confidence by Category", fontsize=17,
             fontweight="bold", color=TEXT_WH)

order = sorted(det["category"].unique())
data_per_cat = [det[det["category"] == c]["confidence"].dropna().values for c in order]

bp = ax.boxplot(data_per_cat, patch_artist=True, notch=True,
                medianprops=dict(color="#FFD166", lw=2.5),
                whiskerprops=dict(color=TEXT_WH),
                capprops=dict(color=TEXT_WH),
                flierprops=dict(marker="o", markersize=3, alpha=0.4,
                                markerfacecolor=PALETTE[2]))
for patch, clr in zip(bp["boxes"], PALETTE[:len(order)]):
    patch.set_facecolor(clr)
    patch.set_alpha(0.7)

ax.set_xticks(range(1, len(order)+1))
ax.set_xticklabels(order, rotation=35, ha="right", fontsize=9)
ax.set_ylabel("Confidence Score", fontsize=12)
ax.set_ylim(0.5, 1.05)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "03_confidence_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Mean vs Median Confidence per Category (grouped bar)
# ═══════════════════════════════════════════════════════════════════════════════
print("4. Mean vs Median Confidence …")
fig, ax = plt.subplots(figsize=(13, 6))
fig.suptitle("Mean vs Median Detection Confidence per Category",
             fontsize=17, fontweight="bold", color=TEXT_WH)

x   = np.arange(len(rca))
w   = 0.35
ax.bar(x - w/2, rca["mean_top1_prob"],   width=w, color=PALETTE[0], label="Mean",   alpha=0.88, edgecolor="#00000040")
ax.bar(x + w/2, rca["median_top1_prob"], width=w, color=PALETTE[3], label="Median", alpha=0.88, edgecolor="#00000040")

ax.set_xticks(x)
ax.set_xticklabels(rca["category"], rotation=35, ha="right", fontsize=9)
ax.set_ylabel("Confidence Score", fontsize=12)
ax.set_ylim(0.75, 1.0)
ax.legend(facecolor=CARD_BG, labelcolor=TEXT_WH)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "04_mean_vs_median_confidence.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. GNN Performance Gauge / Metric Cards
# ═══════════════════════════════════════════════════════════════════════════════
print("5. GNN Metrics Summary …")
gnn_path = os.path.join(RESULTS, "gnn_metrics.json")
raw_bytes = open(gnn_path, "rb").read()
# Handle UTF-16 BOM (Windows saves files this way sometimes)
if raw_bytes[:2] in (b'\xff\xfe', b'\xfe\xff'):
    gnn_text = raw_bytes.decode("utf-16")
else:
    gnn_text = raw_bytes.decode("utf-8")
gnn = json.loads(gnn_text)

auc  = gnn.get("auc",  0.85)
loss = gnn.get("loss", 0.45)

fig = plt.figure(figsize=(10, 5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("GNN Model Performance Summary", fontsize=18,
             fontweight="bold", color=TEXT_WH, y=1.03)

# AUC donut
ax1 = fig.add_subplot(1, 2, 1)
ax1.set_facecolor(CARD_BG)
vals = [auc, 1 - auc]
wedge_colors = [PALETTE[0], "#2a2a4a"]
wedges, _ = ax1.pie(vals, startangle=90, colors=wedge_colors,
                    wedgeprops=dict(width=0.42, edgecolor=DARK_BG, linewidth=3))
ax1.text(0, 0,  f"{auc:.2f}", ha="center", va="center",
         fontsize=28, fontweight="bold", color=TEXT_WH)
ax1.text(0, -0.28, "AUC-ROC", ha="center", va="center",
         fontsize=11, color=PALETTE[3])
ax1.set_title("Test AUC", fontsize=13, fontweight="bold", color=TEXT_WH, pad=12)

# Loss bar gauge
ax2 = fig.add_subplot(1, 2, 2)
ax2.set_facecolor(CARD_BG)
max_loss = 1.0
ax2.barh([""], [max_loss], color="#2a2a4a", height=0.55)
ax2.barh([""], [loss],     color=PALETTE[2], height=0.55)
ax2.set_xlim(0, max_loss)
ax2.set_xlabel("Loss Value", fontsize=11)
ax2.text(loss + 0.02, 0, f"{loss:.2f}", va="center", fontsize=20,
         fontweight="bold", color=TEXT_WH)
ax2.set_title("Test Loss", fontsize=13, fontweight="bold", color=TEXT_WH, pad=12)
ax2.grid(axis="x", alpha=0.3)

fig.tight_layout()
save(fig, "05_gnn_performance_summary.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Graph Node Type Distribution (pie)
# ═══════════════════════════════════════════════════════════════════════════════
print("6. Graph Node Distribution …")
nodes = pd.read_csv(os.path.join(GRAPHS, "nodes.csv"))

type_counts = nodes["node_type"].value_counts()

fig, ax = plt.subplots(figsize=(8, 8))
fig.suptitle("Graph Node Type Distribution", fontsize=17,
             fontweight="bold", color=TEXT_WH)

wedge_colors = PALETTE[:len(type_counts)]
wedges, texts, autotexts = ax.pie(
    type_counts.values,
    labels=type_counts.index,
    autopct="%1.1f%%",
    startangle=140,
    colors=wedge_colors,
    pctdistance=0.75,
    wedgeprops=dict(edgecolor=DARK_BG, linewidth=2),
)
for t in texts:    t.set_color(TEXT_WH); t.set_fontsize(12)
for a in autotexts: a.set_color(DARK_BG); a.set_fontweight("bold"); a.set_fontsize(10)

total = type_counts.sum()
ax.text(0, 0, f"{total:,}\nNodes", ha="center", va="center",
        fontsize=14, fontweight="bold", color=TEXT_WH)

fig.tight_layout()
save(fig, "06_graph_node_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Feature Scatter (Node Feature Space)
# ═══════════════════════════════════════════════════════════════════════════════
print("7. Node Feature Scatter …")
def parse_feat(s):
    try:
        v = ast.literal_eval(s)
        return v[0], v[1]
    except:
        return np.nan, np.nan

nodes[["feat0", "feat1"]] = nodes["features"].apply(
    lambda s: pd.Series(parse_feat(s))
)
nodes.dropna(subset=["feat0", "feat1"], inplace=True)

unique_types = nodes["node_type"].unique()
type_color   = {t: PALETTE[i] for i, t in enumerate(unique_types)}

# Sample for readability
sample = nodes.sample(min(2000, len(nodes)), random_state=42)

fig, ax = plt.subplots(figsize=(10, 7))
fig.suptitle("Graph Node Feature Space (2D Scatter)", fontsize=17,
             fontweight="bold", color=TEXT_WH)

for ntype in unique_types:
    sub = sample[sample["node_type"] == ntype]
    ax.scatter(sub["feat0"], sub["feat1"],
               c=type_color[ntype], label=ntype, alpha=0.55, s=18,
               edgecolors="none")

ax.set_xlabel("Feature Dimension 0", fontsize=12)
ax.set_ylabel("Feature Dimension 1", fontsize=12)
ax.legend(facecolor=CARD_BG, labelcolor=TEXT_WH, fontsize=10,
          markerscale=1.8, framealpha=0.7)
ax.grid(True, alpha=0.25)
fig.tight_layout()
save(fig, "07_node_feature_scatter.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Edge Type Distribution (bar)
# ═══════════════════════════════════════════════════════════════════════════════
print("8. Edge Type Distribution …")
edges = pd.read_csv(os.path.join(GRAPHS, "edges.csv"))
edge_types = edges["edge_type"].value_counts()

fig, ax = plt.subplots(figsize=(9, 5))
fig.suptitle("Graph Edge Type Distribution", fontsize=17,
             fontweight="bold", color=TEXT_WH)

bars = ax.bar(edge_types.index, edge_types.values,
              color=PALETTE[:len(edge_types)], edgecolor="#00000040",
              linewidth=0.8, width=0.5)
for bar, val in zip(bars, edge_types.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
            f"{val:,}", ha="center", va="bottom", fontsize=11,
            color=TEXT_WH, fontweight="bold")

ax.set_xlabel("Edge Type", fontsize=12)
ax.set_ylabel("Number of Edges", fontsize=12)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "08_edge_type_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. BBox Spatial Heatmap (x_center, y_center density)
# ═══════════════════════════════════════════════════════════════════════════════
print("9. Defect Spatial Heatmap …")
fig, ax = plt.subplots(figsize=(8, 8))
fig.suptitle("Defect Spatial Heatmap (Normalised Image Coordinates)",
             fontsize=15, fontweight="bold", color=TEXT_WH)

h, xedges, yedges = np.histogram2d(
    det["x_center"], det["y_center"], bins=40, range=[[0,1],[0,1]]
)
im = ax.imshow(h.T, origin="lower", extent=[0,1,0,1],
               aspect="equal", cmap="plasma", interpolation="bilinear")
cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Defect Count", color=TEXT_WH)
cb.ax.yaxis.set_tick_params(color=TEXT_WH)
plt.setp(cb.ax.yaxis.get_ticklabels(), color=TEXT_WH)

ax.set_xlabel("Normalised X (x_center)", fontsize=12)
ax.set_ylabel("Normalised Y (y_center)", fontsize=12)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.tight_layout()
save(fig, "09_defect_spatial_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 10. BBox Size Distribution (area histogram per category, strip)
# ═══════════════════════════════════════════════════════════════════════════════
print("10. BBox Area Distribution …")
fig, ax = plt.subplots(figsize=(13, 6))
fig.suptitle("Bounding Box Area Distribution by Category",
             fontsize=17, fontweight="bold", color=TEXT_WH)

bins = np.linspace(0, 1, 40)
for i, cat in enumerate(sorted(det["category"].unique())):
    sub = det[det["category"] == cat]["bbox_area"].dropna()
    ax.hist(sub, bins=bins, histtype="step", lw=1.5,
            color=PALETTE[i % len(PALETTE)], label=cat, alpha=0.85)

ax.set_xlabel("Normalised BBox Area", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.legend(loc="upper right", fontsize=8, ncol=2,
          facecolor=CARD_BG, labelcolor=TEXT_WH)
ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "10_bbox_area_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 11. mAP Improvement Curve (highlight best epoch)
# ═══════════════════════════════════════════════════════════════════════════════
print("11. mAP50 Improvement …")
fig, ax = plt.subplots(figsize=(11, 5))
fig.suptitle("mAP@50 Over Training Epochs",
             fontsize=17, fontweight="bold", color=TEXT_WH)

mAP50 = yolo["metrics/mAP50(B)"]
epochs = yolo["epoch"]
best_idx = mAP50.idxmax()

ax.fill_between(epochs, mAP50, alpha=0.2, color=PALETTE[0])
ax.plot(epochs, mAP50, color=PALETTE[0], lw=2, label="mAP@50")
ax.scatter(epochs[best_idx], mAP50[best_idx], color=PALETTE[6],
           zorder=5, s=120, label=f"Best: {mAP50[best_idx]:.4f} @ ep {epochs[best_idx]}")
ax.axhline(mAP50[best_idx], color=PALETTE[6], lw=1, linestyle="--", alpha=0.5)

ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("mAP@50", fontsize=12)
ax.legend(facecolor=CARD_BG, labelcolor=TEXT_WH)
ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "11_mAP50_improvement.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 12. Pipeline Overview Summary Dashboard
# ═══════════════════════════════════════════════════════════════════════════════
print("12. Summary Dashboard …")
fig = plt.figure(figsize=(16, 9))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Defect Detection Pipeline — Results Summary",
             fontsize=20, fontweight="bold", color=TEXT_WH, y=1.01)

gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

# (A) mAP50
ax_a = fig.add_subplot(gs[0, 0])
ax_a.set_facecolor(CARD_BG)
ax_a.fill_between(epochs, mAP50, alpha=0.3, color=PALETTE[0])
ax_a.plot(epochs, mAP50, color=PALETTE[0], lw=2)
ax_a.set_title("mAP@50 Curve", fontsize=11, fontweight="bold")
ax_a.set_xlabel("Epoch", fontsize=9); ax_a.set_ylabel("mAP@50", fontsize=9)
ax_a.grid(alpha=0.25)

# (B) Confidence bar chart (mean per cat)
ax_b = fig.add_subplot(gs[0, 1])
ax_b.set_facecolor(CARD_BG)
ax_b.bar(range(len(rca)), rca["mean_top1_prob"],
         color=PALETTE[:len(rca)], edgecolor="#00000040")
ax_b.set_title("Mean Confidence / Category", fontsize=11, fontweight="bold")
ax_b.set_xticks(range(len(rca)))
ax_b.set_xticklabels(rca["category"], rotation=60, ha="right", fontsize=6)
ax_b.set_ylim(0.75, 1.0); ax_b.grid(axis="y", alpha=0.25)

# (C) Defect counts (horizontal bar)
ax_c = fig.add_subplot(gs[0, 2])
ax_c.set_facecolor(CARD_BG)
sorted_rca = rca.sort_values("total_defects", ascending=True)
ax_c.barh(sorted_rca["category"], sorted_rca["total_defects"],
          color=PALETTE[:len(sorted_rca)], edgecolor="#00000040")
ax_c.set_title("Total Defects / Category", fontsize=11, fontweight="bold")
ax_c.set_xlabel("Count", fontsize=9); ax_c.grid(axis="x", alpha=0.25)
ax_c.tick_params(axis="y", labelsize=7)

# (D) GNN AUC donut
ax_d = fig.add_subplot(gs[1, 0])
ax_d.set_facecolor(CARD_BG)
ax_d.pie([auc, 1-auc], startangle=90,
         colors=[PALETTE[0], "#2a2a4a"],
         wedgeprops=dict(width=0.4, edgecolor=DARK_BG, linewidth=2))
ax_d.text(0, 0, f"{auc:.2f}", ha="center", va="center",
          fontsize=22, fontweight="bold", color=TEXT_WH)
ax_d.set_title(f"GNN AUC-ROC", fontsize=11, fontweight="bold")

# (E) Spatial heatmap (mini)
ax_e = fig.add_subplot(gs[1, 1])
ax_e.set_facecolor(CARD_BG)
h2, xe2, ye2 = np.histogram2d(det["x_center"], det["y_center"],
                               bins=30, range=[[0,1],[0,1]])
ax_e.imshow(h2.T, origin="lower", extent=[0,1,0,1],
            aspect="equal", cmap="plasma", interpolation="bilinear")
ax_e.set_title("Defect Spatial Density", fontsize=11, fontweight="bold")
ax_e.set_xlabel("X", fontsize=9); ax_e.set_ylabel("Y", fontsize=9)

# (F) Node type donut
ax_f = fig.add_subplot(gs[1, 2])
ax_f.set_facecolor(CARD_BG)
ax_f.pie(type_counts.values, labels=type_counts.index,
         autopct="%1.0f%%", startangle=90,
         colors=PALETTE[:len(type_counts)],
         pctdistance=0.75,
         wedgeprops=dict(edgecolor=DARK_BG, linewidth=2),
         textprops=dict(color=TEXT_WH, fontsize=8))
ax_f.set_title("Graph Node Types", fontsize=11, fontweight="bold")

save(fig, "12_summary_dashboard.png")


print("\nAll visuals saved to:", OUT)
print("Files generated:")
for f in sorted(os.listdir(OUT)):
    if f.endswith(".png"):
        size = os.path.getsize(os.path.join(OUT, f)) // 1024
        print(f"  {f}  ({size} KB)")
