# Spatio-Temporal Graph Convolutional Network for Biomechanical Squat Analysis

This repository contains the official implementation for the project **"A Spatio-Temporal Graph Convolutional Network for Quantitative Biomechanical Analysis of the Barbell Squat."**  
The goal of this project is to evaluate whether modeling the human body as a graph improves biomechanical fault detection compared to sequential models such as LSTMs.

---

## 1. Overview

The barbell squat involves complex multi-joint coordination, making it prone to biomechanical faults such as dynamic knee valgus or lumbar flexion. Sequential models (e.g., LSTMs) flatten skeleton data into simple coordinate sequences and therefore ignore the underlying structure of the human body.

This project tests the hypothesis that **graph-based skeletal modeling** is essential for accurate biomechanical analysis. A **Spatio-Temporal Graph Convolutional Network (ST-GCN)** is compared against an LSTM baseline.

---

## 2. Method Summary

### 2.1 Baseline: LSTM (Structure-Agnostic)

The LSTM receives flattened 3D keypoints per frame:

Frame t
[x1, y1, z1, ..., x33, y33, z33] → LSTM → Classification

This format treats joints as independent values and ignores anatomical relationships.

### 2.2 Proposed: ST-GCN (Structure-Aware)

The ST-GCN constructs a temporal skeleton graph using 33 MediaPipe joints:

- Nodes: joints  
- Edges: anatomical bone connections  
- Temporal links: joint-to-joint connections across frames  

---

## 3. Dataset

This project uses the **Powerlifting Squat Dataset** (Kaggle), consisting of:

- 240 front-view squat videos  
- Pre-extracted MediaPipe 3D keypoints (x, y, z, visibility)  
- Each video represented as per-frame `.npy` files  
- Binary labels: `Valid/` and `Invalid/`

Limitation: All recordings are from a **single front-facing camera**, restricting sagittal-plane (side-view) analysis.

---

## 4. Repository Structure

squat-gcn-project
├── README.md
├── environment.yml
│
├── data/
│ ├── raw/
│ │ ├── Valid/
│ │ └── Invalid/
│
├── notebooks/
│ ├── 01_EDA_and_Preprocessing.ipynb
│ ├── 02_Baseline_LSTM.ipynb
│ └── 03_ST-GCN_Model.ipynb
│
└── src/
├── init.py
├── data_loader.py
├── models.py
├── train.py
└── utils.py


---

## 5. Installation
git clone https://github.com/kanalSuleyman/squat-gcn-project.git
cd squat-gcn-project

conda env create -f environment.yml
conda activate squat-gcn
## 6. Usage
###6.1 Data Preprocessing
Place the Valid/ and Invalid/ folders inside data/raw/, then run:

python src/data_loader.py
This script performs:

Loading of frame sequences

Skeleton normalization (translation, rotation, and scale invariance)

Padding sequences to uniform length

Exporting processed tensors to data/processed/

###6.2 Model Training

#### Train LSTM baseline
python src/train.py --model=lstm --config=configs/lstm_config.json

#### Train ST-GCN
python src/train.py --model=stgcn --config=configs/stgcn_config.json
### 6.3 Notebooks
The directory /notebooks contains:

Exploratory data analysis

Normalization and preprocessing steps

LSTM and ST-GCN training demonstrations

## 7. Architecture Diagrams
### 7.1 ST-GCN Block Diagram

Input Tensor (N, C, T, V)
        │
        ▼
  Spatial Graph Convolution
        │
        ▼
  Temporal Convolution
        │
        ▼
  BatchNorm + Activation
        │
        ▼
      Output
###7.2 Full Processing Pipeline

Raw .npy Frames
        │
        ▼
Preprocessing → Normalization → Padding
        │
        ▼
   (N, C, T, V) Tensor
        │
        ├── LSTM Baseline
        │
        └── ST-GCN Model
              │
              ▼
       Classification Result
	   
## 8. Future Work
Phase 1: Binary Classification
Current goal: Compare LSTM and ST-GCN on the Valid vs. Invalid squat task.
Expected outcome: ST-GCN will outperform LSTM due to explicit modeling of biomechanical structure.

Phase 2: Quantitative Multi-Label Assessment
Future work aims to decompose the "Invalid" label into specific faults using 3D keypoint metrics.

Examples:

Knee Valgus Index:
Uses frontal-plane alignment between hip, knee, and ankle.

Lumbar Flexion ("Butt Wink"):
Investigation of MediaPipe depth (z-coordinate) stability for estimating pelvic tilt, despite single-view limitations.

## 9. License
This project is distributed under the MIT License.

## 10. Acknowledgments
Authors of the ST-GCN architecture

MediaPipe for 3D keypoint extraction

Powerlifting Squat Dataset contributors