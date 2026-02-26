# Capstone Defect Detection and Graph RCA Pipeline

This repository contains an end-to-end Machine Learning pipeline that detects manufacturing defects using Computer Vision and performs Root Cause Analysis (RCA) using a Heterogeneous Graph Neural Network (GNN).

## Architecture Overview

The system processes industrial data through 6 core stages:

1. **Mask to BBox Conversion (`stage1_mask_to_bbox`)**: Parses MVTec AD dataset masks into YOLO-compatible bounding box coordinates and splits them into train/val datasets.
2. **YOLOv8 Detection Training (`stage2_yolov8_train`)**: Trains a computer vision model to identify and locate defects across various categories (e.g., wood, metal_nut, cable).
3. **Inference & CSV Extraction (`stage3_make_csv`)**: Runs YOLO inference to detect defects and extracts their confidence scores and coordinates into a structured `detections.csv`.
4. **Graph Construction (`stage4_graph_builder`)**: Constructs a PyTorch Geometric Heterogeneous Graph mapping defects, images, categories, and batches, assigning them to target machines. Implements rigorous topological features such as Top-K `semantic_spatial` edges and IoU-based `weak_spatial` connectivity with edge weights to prevent over-smoothing.
5. **GNN Training (`stage5_gnn_train`)**: A Heterogeneous Graph Attention Network (GAT) trained using a Cosine Similarity decoder. Predicts the structural probabilities linking specific defects to the machines that probabilistically produced them.
6. **Root Cause Analysis (`stage6_rca`)**: Evaluates the Link Prediction probability distributions, validating the absence of mode collapse and yielding interpretable root cause machine assignments.

## Final Output Deliverables
The consolidated deliverables and best-performing models can be found in the `FINAL_PROJECT_OUTPUT/` directory, which maintains a clean, self-contained record of the final graphs, models, sample images, predictions, and metrics.

## Running the Pipeline
You can run the stages sequentially using the provided scripts corresponding to `stage1_...` through `stage6_...`. Ensure that the configuration files in `configs/` exist with the appropriate hyperparameter configurations.

## Requirements
- Python 3.9+
- PyTorch & PyTorch Geometric
- Ultralytics YOLOv8
- Pandas, Scikit-Learn, and NetworkX
