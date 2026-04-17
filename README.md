# Generative Adversarial Networks (GANs) – MNIST

## Overview

This project implements and analyzes Generative Adversarial Networks (GANs) using a Deep Convolutional GAN (DCGAN) architecture on the MNIST dataset. The goal is to understand GAN training dynamics, identify common instability issues, and apply targeted improvements to enhance performance and output quality.

## Objectives

* Implement a baseline DCGAN model
* Analyze common GAN training issues such as vanishing gradients and mode collapse
* Apply stabilization techniques to improve training
* Compare baseline and improved model performance

## Model Architecture

### Generator

* Uses transposed convolution (ConvTranspose) layers
* Takes a random latent vector (dimension = 100)
* Outputs 28×28 grayscale images
* Activation functions: ReLU (hidden), Tanh (output)

### Discriminator

* Uses convolutional layers
* Downsamples input images to a binary classification (real vs fake)
* Activation: LeakyReLU

### Loss Function

* Binary Cross-Entropy (BCE) loss
* Adversarial min-max optimization between Generator and Discriminator

## Challenges in GAN Training

### Vanishing Gradients

When the discriminator becomes too strong, the generator receives near-zero gradients, halting learning.

### Mode Collapse

The generator produces limited varieties of outputs instead of learning the full data distribution.

## Improvements Implemented

### One-Sided Label Smoothing

* Real labels reduced from 1.0 to 0.9
* Prevents the discriminator from becoming overconfident

### Layer Normalization

* Applied to both generator and discriminator
* Stabilizes training by normalizing feature distributions
* Avoids batch dependency issues of batch normalization

## Experimental Setup

* Dataset: MNIST (28×28 grayscale digits)
* Hardware: Google Colab GPU (T4/V100)
* Optimizer: Adam (β1 = 0.5, β2 = 0.999)
* Learning Rate: 2e-4
* Batch Size: 128
* Latent Dimension: 100
* Epochs: 20

## Results

### Baseline Model

* Blurry and inconsistent digit generation
* Mode collapse observed
* Discriminator dominates training

### Improved Model

* Sharper and more realistic digits
* Increased diversity in outputs
* Stable adversarial training equilibrium

### Loss Behavior

* Baseline: Generator loss diverges, discriminator loss collapses
* Improved: Balanced losses (D ≈ 0.5–0.7, G ≈ 1.0–1.2)

## Comparative Summary

| Aspect        | Baseline GAN       | Improved GAN       |
| ------------- | ------------------ | ------------------ |
| Image Quality | Blurry / artifacts | Sharp / defined    |
| Stability     | Unstable           | Stable equilibrium |
| Diversity     | Mode collapse      | High diversity     |
| Loss Behavior | Diverging          | Balanced           |

## Repository Structure

```
.
├── notebook/
│   └── gan.ipynb
├── report/
│   └── gan_report.pdf
└── README.md
```

## How to Run

1. Open the notebook in Jupyter or Google Colab
2. Install dependencies (JAX, Flax, etc.)
3. Run all cells to train the model

## Conclusion

GAN training is inherently unstable due to adversarial optimization. However, applying techniques such as label smoothing and normalization significantly improves stability and output quality. The improved model successfully learns the MNIST distribution and generates high-fidelity handwritten digits.


