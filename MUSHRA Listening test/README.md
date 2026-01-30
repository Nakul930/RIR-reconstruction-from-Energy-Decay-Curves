Room Impulse Response Reconstruction from Energy Decay Curves

This repository contains the implementation, evaluation, and perceptual validation framework for the project
“Room Impulse Response (RIR) Reconstruction from Energy Decay Curves (EDCs)”.

The goal of this work is to reconstruct perceptually plausible room impulse responses from energy decay curves using two complementary approaches:

A signal-processing–based stochastic reconstruction method.

A neural network–based reconstruction method.

Both approaches are evaluated using objective signal-level metrics and a custom offline MUSHRA-style listening test.

Repository Structure
.
├── mushra_gui.py
├── mushra_results.csv
├── output_mushra/
├── output_mushra_room1/
├── output_mushra_room2/
├── stimuli/
└── README.md

Description of Contents

mushra_gui.py
Python implementation of a custom offline MUSHRA-style listening test interface.
The GUI hides system identities from listeners, presents a visible reference and a hidden reference, and stores listener ratings automatically in CSV format.

mushra_results.csv
CSV file containing listener ratings from the MUSHRA test. Each row corresponds to one listener, and each column corresponds to one stimulus condition.

output_mushra/
Directory containing convolved audio stimuli used for listening tests.

output_mushra_room1/
Stimuli for Room 1, including:

Reference

Hidden reference

Anchor

Statistical reconstruction

Neural reconstruction

output_mushra_room2/
Same structure as Room 1, but generated using the acoustic characteristics of Room 2.

stimuli/
Dry audio signals (speech and music) used for convolution with reconstructed RIRs.

Methodology Overview
Energy Decay Curve Extraction

Energy decay curves are computed from measured or simulated RIRs using backward Schroeder integration.
Noise-floor compensation is applied to prevent infinite decay tails, and all EDCs are normalized before reconstruction.

RIR Reconstruction Methods
Stochastic Reconstruction

The stochastic approach reconstructs the fine structure of the RIR by modulating a deterministic decay envelope with controlled random carriers. The implemented variants include:

Random Sign-Sticky modulation

Velvet noise

A hybrid method combining deterministic direct sound, sparse early reflections, and spectrally shaped late reverberation

Neural Reconstruction

The neural approach uses a physics-informed conditional generative adversarial network (cGAN).
The EDC is used as a conditioning signal, and the generator output is explicitly constrained by the decay envelope to preserve physical consistency.

Perceptual Evaluation (MUSHRA-Style Test)

A custom offline MUSHRA-style listening test was implemented instead of using WebMUSHRA.

Test Design

Visible reference

Hidden reference (identical copy of the reference)

Anchor condition (low-pass filtered RIR)

Statistical reconstruction

Neural reconstruction

Listeners rated the basic audio similarity of each stimulus relative to the reference on a scale from 0 to 100.

Implementation

Graphical interface implemented in Python using Tkinter

Audio playback handled using sounddevice

Listener ratings stored automatically in CSV format

System identities hidden from listeners; only the reference label is visible

Separate listening tests were conducted for Room 1 and Room 2.

Evaluation Metrics
Objective Metrics

Room Impulse Response Mean Squared Error (RIR-MSE)

Pearson correlation coefficient

Log-Spectral Distance (LSD)

Direct-to-Reverberant Ratio (DRR) error

Subjective Metrics

Mean MUSHRA score

Standard deviation across listeners

Comparison between reference, hidden reference, anchor, stochastic method, and neural method

Requirements

The project was developed using Python 3.8 or later.
Required Python packages include:

numpy
scipy
soundfile
sounddevice
pandas
librosa
matplotlib
tkinter

Running the MUSHRA Test

Ensure that the convolved audio stimuli are present in:

output_mushra_room1/

output_mushra_room2/

Run the listening test interface:

python mushra_gui.py


Enter a listener ID and rate all presented stimuli.

Results will be appended automatically to mushra_results.csv.

Notes

No personal or identifiable listener data is stored.

Listener identities are anonymized.

The listening test design follows the general recommendations of ITU-R BS.1534.

The repository is intended for academic use and reproducibility.

Authors

Varun Goli

Himanshu Kiran Naik

Nakul Tiwari

Technische Universität Ilmenau
January 2026







