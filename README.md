# Robust Small-Scale Image Classification using ResNet50 & Mixup

## Overview
This project presents a robust deep learning framework for small-scale image classification using a modified ResNet50 architecture and advanced regularization techniques. The model is designed to classify low-resolution 32×32 RGB images across 10 categories while improving generalization and reducing overfitting.

The project focuses on preserving spatial information in low-resolution inputs and enhancing model robustness using Manifold Mixup augmentation and Label Smoothing.

---

## Features
- Modified ResNet50 architecture optimized for 32×32 images
- Manifold Mixup augmentation for improved generalization
- Label Smoothing regularization
- Advanced preprocessing and augmentation pipeline
- OneCycleLR learning rate scheduling
- Mixed precision GPU training
- Macro F1-score based evaluation

---

## Dataset
The dataset contains 32×32 RGB images belonging to the following 10 classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

### Dataset Split
- Training Set
- Validation Set (10% stratified split)
- Test Set

---

## Model Architecture

### Modified ResNet50
The standard ResNet50 architecture was adapted for low-resolution image classification:

- Replaced initial `7×7` convolution with `3×3 stride-1` convolution
- Removed early max pooling layer
- Adjusted final fully connected layer for 10-class classification

These modifications help preserve spatial information in small images.

---

## Data Augmentation

### Spatial & Color Transformations
- Random Crop
- Horizontal Flip
- Color Jitter
- Normalization

### Manifold Mixup
Mixup augmentation is applied during training to improve model generalization and reduce overfitting.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate Scheduler | OneCycleLR |
| Epochs | 100 |
| Batch Training | Mixed Precision |
| Hardware | Dual NVIDIA Tesla T4 GPUs |

---

### Key Achievements
- Improved low-resolution feature preservation
- Reduced overfitting using Mixup and Label Smoothing
- Stable convergence using OneCycleLR scheduling

---

## Tech Stack
- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- CUDA

---

# Future Improvements
WideResNet implementation
Vision Transformer (ViT) integration
Advanced attention mechanisms
Hyperparameter optimization
