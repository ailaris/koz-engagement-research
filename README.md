
# Köz | Student Engagement Estimation

A comparative study of lightweight computer vision models for visual student engagement estimation.

## Overview

Köz is an educational technology research project exploring computer vision approaches to student engagement estimation from video data.

This study investigates the trade-off between classification performance and computational efficiency, with a particular focus on lightweight neural network architectures suitable for resource-constrained environments.

The repository contains model implementations, training scripts, trained model weights, preprocessing utilities, and experimental results.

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

### Data preparation

- Training samples: 26,365 frames
- Validation samples: 6,756 frames
- Input resolution: 112 × 112 pixels
- Frame extraction rate: 0.5 FPS
- Face detection: OpenCV Haar Cascade
- Normalization: ImageNet mean and standard deviation

Approximately 95.5% of the training samples belong to classes 2 and 3, resulting in substantial class imbalance.

The original dataset and extracted facial images are not distributed through this repository.

## Model Architectures

The study compares five model configurations:

- **Light FER** — a lightweight CNN-based approach inspired by facial expression recognition architectures.
- **Head Pose** — a compact model exploring head-pose-related visual features.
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

The findings partially support the research hypothesis. However, further independent evaluation is required.

## Repository Structure

```text
koz-engagement-research/
├── weights/
│   ├── cnn_vit_engagement.pt
│   ├── fusion_engagement.pt
│   ├── fusion_weighted_engagement.pt
│   ├── head_pose_engagement.pt
│   └── light_fer_engagement.pt
├── results/
│   └── Training logs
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
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

For GPU-accelerated execution, install a PyTorch distribution compatible with the available hardware.

## Research Limitations

The reported results should be interpreted within the scope of the experimental setup.

- Substantial class imbalance in DAiSEE.
- Potential ambiguity in engagement annotations.
- Frame-level rather than video-level evaluation.
- Absence of an independent test-set evaluation.
- No repeated training runs to assess statistical variability.
- Limited evaluation of generalization across environments.
- No end-to-end performance evaluation on target edge devices.

Visual behaviour is an indirect indicator of engagement and cannot reliably establish a person's cognitive state.

The current models are intended for research and experimental evaluation, not autonomous student assessment or high-stakes educational decisions.

## Future Work

- Independent test-set evaluation.
- Video-level temporal aggregation.
- Detailed per-class error analysis.
- Real-time webcam inference prototype.
- End-to-end latency benchmarking.
- Evaluation under varying lighting and camera conditions.
- Privacy-preserving local inference.

## Project Status

The comparative experimental study has been completed.

A real-time inference prototype is planned as the next stage of development. The system is not currently validated for classroom deployment.

## Authors

- Adina Ibraimova
- Zhanerke Almakhan

Bilim-Innovation Lyceum, Kazakhstan

Research project, 2026.

## Acknowledgements

This research uses the DAiSEE dataset and draws upon existing work in computer vision, facial expression recognition, lightweight neural networks, and vision transformers.

AI-assisted tools were used during code development.

## References

- [DAiSEE: Dataset for Affective States in E-Environments](https://people.iith.ac.in/vineethnb/resources/daisee/index.html)
- [PyTorch](https://pytorch.org/)
- [OpenCV](https://opencv.org/)
