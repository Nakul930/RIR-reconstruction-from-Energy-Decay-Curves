# Room Impulse Response (RIR) Reconstruction Project

This repository contains the complete implementation of my Master's Thesis project on reconstructing Room Impulse Responses using both **Deep Learning (Neural)** and **Signal Processing (Stochastic)** approaches.

It also includes the subjective evaluation framework (MUSHRA) used to validate these methods against human perception.

## Project Modules

This repository is organized into three main components. Click on a module to view its specific documentation and usage instructions:

### 1. [Neural Reconstruction](./Neural%20Reconstruction)
* **Method:** Conditional GAN (Generative Adversarial Network) based on U-Net architecture.
* **Input:** Energy Decay Curve (EDC) + Noise.
* **Key Files:** `model.py`, `train.py`, `inference.py`.
* **Dependencies:** PyTorch, CUDA (optional).
* [> Go to Neural Documentation](./Neural%20Reconstruction)

### 2. [Stochastic Reconstruction](./Stochastic%20Reconstruction)
* **Method:** Digital Signal Processing using Velvet Noise and Random Sign-Sticky (RSS) algorithms.
* **Input:** Energy Decay Curve (EDC).
* **Key Files:** `generate_ultra_hybrid.py`, `edc_to_rir_velvet_noise.py`.
* **Dependencies:** NumPy, SciPy, Librosa.
* [> Go to Stochastic Documentation](./Stochastic%20Reconstruction)

### 3. [MUSHRA Listening Test](./MUSHRA%20Listening%20test)
* **Purpose:** Subjective evaluation of the generated RIRs.
* **Format:** MUSHRA (Multiple Stimuli with Hidden Reference and Anchor) web interface.
* **Status:** Contains the test interface code and result logs.
* [> Go to Listening Test](./MUSHRA%20Listening%20test)

## Comparison Summary

| Feature | Neural Approach | Stochastic Approach |
| :--- | :--- | :--- |
| **Core Tech** | Deep Learning (GANs) | DSP (Velvet Noise/Shaped Noise) |
| **Computational Cost** | High (Requires GPU Training) | Very Low (CPU only) |
| **Data Requirement** | Large dataset of RIRs | Single EDC curve |
| **Pros** | Captures complex early reflections | Extremely fast, smooth late tail |
| **Cons** | Training time, large model size | Synthetic texture, less realistic early part |

## Quick Start
Each folder contains its own `requirements.txt` and `README.md`. Please navigate to the specific module you wish to run and follow the local installation instructions.