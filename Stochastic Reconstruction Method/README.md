# Stochastic RIR Generator

This repository contains Python implementations of various **stochastic and hybrid algorithms** for synthesizing Room Impulse Responses (RIRs) from Energy Decay Curves (EDCs). Unlike neural approaches, these methods use signal processing techniques like Velvet Noise and Random Sign-Sticky (RSS) logic to reconstruct realistic reverberation.

## Project Structure

### 1. Preprocessing
* **`generate_edc.py`**: Extracts a robust Energy Decay Curve (EDC) from a real audio recording. It includes noise floor compensation and truncation detection to ensure clean input data.

### 2. Generators (Algorithms)
This repository offers four different reconstruction strategies:

* **`edc_to_rir_velvet_noise.py` (Standard Velvet)**:
    Uses sparse pulses (Velvet Noise) to reconstruct the RIR. This method is computationally efficient and excellent for generating late reverberation tails.

* **`edc_to_rir_RSS.py` (RSS Method)**:
    **Random Sign-Sticky.** Each sample has a high probability (e.g., 90%) of keeping the same polarity as the previous one. This creates a more coherent, less "hissy" texture than standard white noise.

* **`edc_rir_sticky_velvet.py` (Hybrid: Sticky + Velvet)**:
    Combines the sparsity of Velvet noise with the coherence of RSS. Useful for shaping specific frequency characteristics while maintaining low computational cost.

* **`generate_ultra_hybrid.py` (Advanced)**:
    *(Formerly `test.py`)* - A complex pipeline that utilizes:
    * **Shaped Brownian noise (1/f²)** for smooth textures.
    * **Deterministic "prime spacing"** for early reflections.
    * **"Subtractive Hole" technique** to improve Direct-to-Reverberant Ratio (DRR) by carving out space for the direct sound.

### 3. Evaluation
* **`evaluate.py`**: A comprehensive metrics suite that calculates:
    * RIR-MSE (Mean Squared Error)
    * Pearson Correlation
    * Log-Spectral Distance (LSD)
    * DRR Deviation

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

## Usage

### Step 1: Prepare Data
Place your reference `.wav` file in the `data/input_wavs/` folder.

### Step 2: Extract EDC
Run the extractor to get the decay curve from your audio file:
```bash
python generate_edc.py