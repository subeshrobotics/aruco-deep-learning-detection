# Deep Learning-Based ArUco Marker Classification & YOLOv2 Detection

MATLAB Deep Learning Toolbox project (UWE Bristol — Advanced Vision for Localisation and Mapping) evaluating transfer-learning CNN architectures for **100-class distorted ArUco marker classification** and training a **YOLOv2 (ResNet-18 backbone)** object detector for scene-level marker localisation.

![YOLOv2 ArUco Marker Detections](media/yolov2_detections.png)

## Overview
Fiducial markers such as ArUco tags are widely used in robotic localisation, pose estimation, and visual SLAM, but classical thresholding pipelines degrade under perspective warping, partial occlusion, blur, and image noise. This project implements and benchmarks two deep-learning stages in **MATLAB**:

1. **Stage 1 — 100-Class Marker Classification:** Fine-tunes three pretrained CNNs (**ResNet-18**, **GoogLeNet**, and **AlexNet**) via transfer learning on distorted marker datasets (`File 2` and `File 3`).
2. **Stage 2 — Scene-Level Marker Localisation:** Trains a **YOLOv2** detector built on a **ResNet-18** feature extractor (`res5b_relu`) using ground-truth bounding boxes (`File 4` and `File 5`) to locate markers in cluttered indoor scenes.

## Stage 1: Multi-Class CNN Classification Benchmark
Each pretrained architecture had its final fully connected and classification layers replaced for **100 ArUco marker classes** and was trained using **SGDM** (`InitialLearnRate = 0.0002`, `MiniBatchSize = 32`, `75% / 25%` stratified train/validation split) on a single GPU.

| Architecture | File 2 Validation Accuracy | File 3 Validation Accuracy | Epochs (File 2 / File 3) |
| :--- | :---: | :---: | :---: |
| **ResNet-18 (`Rnet`)** | **99.84%** | **97.88%** | 10 / 10 |
| **GoogLeNet (`Gnet`)** | 96.28% | 97.16% | 5 / 10 |
| **AlexNet (`Anet`)** | 99.12% | 79.88% | 5 / 10 |

![100-Class CNN Classification Benchmark](media/classification_benchmark.png)

### Key Classification Findings
- **ResNet-18** achieved the highest accuracy on both datasets (**99.84%** on File 2; **97.88%** on File 3), showing strong resilience to higher geometric distortion and noise thanks to its residual skip connections.
- **GoogLeNet** maintained steady generalisation across both datasets (**96.28%** → **97.16%**), whereas **AlexNet** degraded sharply on the harder File 3 distortions (**99.12%** → **79.88%**).

![ResNet-18 Training Progress Curves](media/rnet_training_curves.png)

![ResNet-18 100-Class Confusion Matrices](media/rnet_confusion_matrix.png)

## Stage 2: YOLOv2 Object Detection (ResNet-18 Backbone)
- **Pipeline (`src/detect_aruco_yolov2.m`):** Loads `labelsGroundTruth` bounding-box tables (`70%` train / `10%` validation / `20%` test), estimates anchor boxes via `estimateAnchorBoxes`, attaches YOLOv2 detection heads onto `resnet18` (`res5b_relu`, `[224 224 3]` input), and trains with **Adam** (`InitialLearnRate = 0.001`, `MiniBatchSize = 12`, `MaxEpochs = 100`, single GPU).
- **Results:** Converged in ~4 minutes per dataset, achieving **Validation RMSE = 0.078** on `File 4` and **Validation RMSE = 0.100** on `File 5`, accurately localising ArUco markers against cluttered indoor backgrounds.

![YOLOv2 Training and Validation RMSE Curves](media/yolov2_training_rmse.png)

## Repository Contents
- `src/`
  - `classify_aruco_resnet18.m` — ResNet-18 transfer-learning script for 100-class ArUco classification and confusion-matrix evaluation
  - `classify_aruco_benchmark.m` — Unified transfer-learning benchmark supporting `resnet18`, `googlenet`, and `alexnet`
  - `detect_aruco_yolov2.m` — YOLOv2 (ResNet-18 backbone) anchor estimation, GPU training, `evaluateDetectionPrecision` scoring, and detection visualisation
- `media/` — YOLOv2 real-scene detections, CNN accuracy benchmark chart, ResNet-18 training curves, 100-class confusion matrices, and YOLOv2 RMSE curves
- `docs/` — Full technical report (`ArUco_Deep_Learning_Report.pdf`)

## Tech Stack
- **Tools & Frameworks:** MATLAB, Deep Learning Toolbox, Computer Vision Toolbox
- **Models & Methods:** ResNet-18, GoogLeNet, AlexNet, YOLOv2, Transfer Learning, SGDM, Adam, Anchor-Box Estimation
