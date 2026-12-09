# Köz | Student Engagement Estimation

A comparative study of lightweight computer vision models for visual student engagement estimation.

## Overview

Köz is an educational technology research project exploring computer vision approaches to student engagement estimation from video data.

This study investigates the trade-off between classification performance and computational efficiency, with a particular focus on lightweight neural network architectures suitable for resource-constrained environments.

The repository contains model implementations, training scripts, pretrained model weights, preprocessing utilities, and an interactive Streamlit application for real-time model comparison.

## Research Objective

The primary objective is to evaluate whether lightweight computer vision models can achieve classification performance comparable to larger architectures while requiring fewer trainable parameters.

Five model configurations are evaluated under consistent experimental conditions using the DAiSEE dataset.

## Dataset

The experiments are conducted using [DAiSEE](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) (Dataset for Affective States in E-Environments).

The engagement classification task consists of four levels:

| Class | Engagement level |
|-------|------------------|
| 0 | Very Low |
| 1 | Low |
| 2 | High |
| 3 | Very High |

### Data Preparation

- Training samples: 26,365 frames
- Validation samples: 6,756 frames
- Input resolution: 112 × 112 pixels
- Frame extraction rate: 0.5 FPS
- Face detection: OpenCV Haar Cascade
- Normalization: ImageNet mean and standard deviation

Approximately 95.5% of the training samples belong to classes 2 and 3, resulting in substantial class imbalance.

## Model Architectures

The study compares five model configurations:

- **Light FER** — a lightweight CNN-based approach inspired by facial expression recognition architectures.
- **Head Pose** — a compact CNN inspired by head pose estimation architectures.
- **CNN + ViT** — a hybrid architecture combining convolutional feature extraction with transformer-based processing.
- **Fusion** — a two-stream architecture combining facial appearance and motion information derived from consecutive frames.
- **Weighted Fusion** — a Fusion model configuration incorporating class-weighted training.

## Experimental Methodology

The models were trained and evaluated using consistent training and validation splits.

| Training configuration | Value |
|------------------------|-------|
| Framework | PyTorch |
| Training epochs | 15 |
| Optimizer | AdamW |
| Learning rate scheduler | CosineAnnealingLR |
| Checkpoint selection | Validation Macro-F1 |

Evaluation metrics include:

- Classification accuracy
- Macro-averaged F1 score
- Number of trainable parameters
- CPU and GPU inference latency

Macro-F1 is particularly important due to the substantial class imbalance in the dataset.

## Experimental Results

### Classification Performance

| Model | Parameters | Val. Accuracy | Val. Macro-F1 |
|-------|-----------:|--------------:|--------------:|
| Head Pose | 29,004 | 0.564 | 0.255 |
| CNN + ViT | 103,884 | **0.575** | 0.244 |
| Fusion | **11,144** | 0.560 | 0.260 |
| Weighted Fusion | **11,144** | 0.383 | **0.264** |
| Light FER | 58,628 | 0.511 | 0.261 |

### Inference Performance

| Model | CPU (ms/frame) | GPU (ms/frame) |
|-------|---------------:|---------------:|
| Head Pose | **1.84** | **0.54** |
| CNN + ViT | 3.83 | 1.24 |
| Fusion | 2.71 | 1.40 |
| Light FER | 2.38 | 1.23 |

These measurements represent individual model forward passes and exclude face detection, video acquisition, and preprocessing overhead.

### Key Findings

- CNN + ViT achieved the highest validation accuracy.
- Weighted Fusion achieved the highest validation Macro-F1.
- Fusion contains approximately 9.3 times fewer trainable parameters than CNN + ViT, with a difference of only 1.5 percentage points in validation accuracy.
- Head Pose achieved the lowest measured inference latency.
- A smaller parameter count does not necessarily result in faster inference across different hardware configurations.

## Live Demonstration

An interactive Streamlit application is included for real-time comparison of three trained models:

| Model | Trainable Parameters |
|-------|---------------------:|
| CNN + ViT | 103,884 |
| Fusion | 11,144 |
| Weighted Fusion | 11,144 |

### Features

- Live webcam input with automatic face detection.
- Simultaneous comparison of three models using the same facial input.
- Four engagement levels: Very Low, Low, High, and Very High.
- Class probability visualization.
- Real-time model inference latency.
- Model parameter count comparison.
- Temporal smoothing using the three most recent predictions.
- Local CPU inference without saving camera frames.

Predictions are generated approximately every two seconds, matching the frame sampling interval used during training.

The application estimates visual indicators of engagement rather than directly measuring cognitive attention.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/ailaris/koz-engagement-research.git
cd koz-engagement-research
```

### 2. Create a Virtual Environment

Python 3.12 is recommended.

```bash
python -m venv .venv
```

### 3. Activate the Environment

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Launch the Live Demo

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

Enable camera access and start the demonstration.

The application uses pretrained model weights included in the repository. No additional training or dataset download is required.

The demo runs locally and can operate offline after the required dependencies have been installed. A publicly hosted version is not currently available.

## Repository Structure

```text
koz-engagement-research/
├── weights/
│   ├── cnn_vit_engagement.pt
│   ├── fusion_engagement.pt
│   ├── fusion_weighted_engagement.pt
│   └── head_pose_engagement.pt
├── app.py
├── inference.py
├── benchmark.py
├── dataset.py
├── labels.py
├── model_cnn_vit.py
├── model_fusion.py
├── model_head_pose.py
├── model_light_fer.py
├── preprocess.py
├── train.py
├── train_fusion.py
├── test_camera.py
├── test_models.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Future Work

- Independent test-set evaluation.
- Video-level temporal aggregation.
- Detailed per-class error analysis.
- Class-weighted training of CNN + ViT.
- End-to-end latency benchmarking.
- Evaluation under varying lighting and camera conditions.
- Deployment on resource-constrained devices.

## Authors

- Adina Ibraimova
- Zhanerke Almakhan

Research project, 2026.

## Acknowledgements

This research uses the DAiSEE dataset and draws upon existing work in computer vision, facial expression recognition, lightweight neural networks, and vision transformers.

AI-assisted tools were used during code development.

## References

- [DAiSEE: Dataset for Affective States in E-Environments](https://people.iith.ac.in/vineethnb/resources/daisee/index.html)
- [PyTorch](https://pytorch.org/)
- [OpenCV](https://opencv.org/)
- [Streamlit](https://streamlit.io/)