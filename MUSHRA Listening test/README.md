Room Impulse Response Reconstruction from Energy Decay Curves

This repository contains the implementation and evaluation framework for the project
“Room Impulse Response (RIR) Reconstruction from Energy Decay Curves (EDCs)”.

The project investigates two different approaches for reconstructing time-domain room impulse responses from energy decay curves:

Statistical (Stochastic) Reconstruction

Neural Network–based Reconstruction

Both objective signal-level metrics and a custom MUSHRA-style perceptual listening test are used for evaluation.
.
├── mushra_gui.py
├── mushra_results.csv
├── output_mushra_room1/
├── output_mushra_room2/
└── README.md

Folder Description

mushra_gui.py
Python-based graphical user interface for running an offline MUSHRA-style listening test.
The interface hides system identities from listeners, includes a visible reference and a hidden reference, and stores results in CSV format.

mushra_results.csv
Collected MUSHRA ratings from listeners. Each row corresponds to one listener, and columns represent individual test conditions.

output_mushra/
Contains convolved audio stimuli generated using reconstructed RIRs.

output_mushra_room1/
Listening test stimuli for Room 1, including:

Reference RIR

Hidden reference

Anchor

Statistical reconstruction

Neural reconstruction

output_mushra_room2/
Same structure as Room 1, but for Room 2.

stimuli/
Dry audio signals (speech and music) used for convolution with reconstructed RIRs.
Methodology Overview
1. Energy Decay Curve (EDC) Extraction

Backward Schroeder integration is applied to measured or simulated RIRs.

Noise-floor compensation is used to avoid infinite decay tails.

EDCs are normalized and stored for further processing.

2. RIR Reconstruction Approaches
Statistical Reconstruction

Random Sign-Sticky (RSS)

Velvet noise

Hybrid method with:

Deterministic direct sound

Sparse early reflections

Spectrally shaped late reverberation

Neural Reconstruction

Physics-informed conditional GAN (cGAN)

EDC used as conditioning input

Spectral loss combined with adversarial loss

Explicit enforcement of decay envelope

🎧 MUSHRA-Style Listening Test

A custom offline MUSHRA-style test was implemented instead of using WebMUSHRA.

Key Features

Visible Reference

Hidden Reference (identical signal)

Anchor (low-pass filtered RIR)

Statistical reconstruction

Neural reconstruction

Audio system names hidden from listeners (displayed as Audio 1, Audio 2, …)

Listener Instructions

Listeners rated the basic audio similarity of each stimulus relative to the reference on a scale from:

0 → very poor similarity

100 → identical to the reference

Implementation

GUI built with Tkinter

Audio playback via sounddevice

Results stored automatically in CSV format

 + Evaluation
Objective Metrics

RIR Mean Squared Error (MSE)

Pearson Correlation

Log-Spectral Distance (LSD)

Direct-to-Reverberant Ratio (DRR) error

Subjective Metrics

Mean MUSHRA score

Standard deviation across listeners

Comparison between:

Reference

Hidden reference

Anchor

Statistical method

Neural method

Separate results are reported for Room 1 and Room 2.

numpy
scipy
soundfile
sounddevice
pandas
tkinter
matplotlib
librosa

Running the MUSHRA Test

Ensure convolved audio files are present in:

output_mushra_room1/

output_mushra_room2/

Run the GUI:
python mushra_gui.py
Enter listener ID and rate all stimuli.

Results are appended to mushra_results.csv.

📌 Notes

No personal data is stored.

Listener identities are anonymized.

The project follows the recommendations of ITU-R BS.1534 where applicable.

Designed for offline academic evaluation.

 Authors

Varun Goli

Himanshu Kiran Naik

Nakul Tiwari

Technische Universität Ilmenau
January 2026







