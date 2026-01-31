# RIR-GAN: Neural Room Impulse Response Generator

This repository contains a PyTorch implementation of a Generative Adversarial Network (GAN) designed to synthesize Room Impulse Responses (RIRs) based on Energy Decay Curve (EDC) conditions.

## Project Structure

* **`model.py`**: Contains the `RIRGenerator` (U-Net based architecture) and `RIRDiscriminator`.
* **`train.py`**: Main training loop implementing LSGAN loss and STFT spectral loss.
* **`preprocess.py`**: Prepares raw audio data by calculating robust EDC and normalizing audio for training.
* **`rir_to_edc.py`**: Helper script to extract the Energy Decay Curve (EDC) from any real `.wav` file.
* **`inference.py`**: The main generator script. It takes an EDC (from a file or synthetic) and generates the corresponding RIR.
* **`evaluate_metrics.py`**: Calculates RIR-MSE, Pearson Correlation, and Spectral MSE between target and generated RIRs.
* **`final_test.py`**: A quick-start script to generate a standard 1.0s reverberation for testing.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-gitlab-url>
    cd <repo-name>
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Dataset Preparation (For Training)

If you wish to train the model yourself:

1. Download the dataset from https://zenodo.org/records/4139416. 
2.  Place your raw RIR `.wav` files in the `data/real_rirs_raw/` folder.
3.  Run the preprocessing script to generate paired data (Audio + EDC):
    ```bash
    python preprocess.py
    ```
    This will create processed data in `data/processed/`.

## Training

To train the model from scratch:

```bash
python train.py
