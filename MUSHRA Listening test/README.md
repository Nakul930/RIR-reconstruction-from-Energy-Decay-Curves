Room Impulse Response Reconstruction from Energy Decay Curves

This repository contains the implementation, evaluation, and perceptual validation framework for the project
Room Impulse Response (RIR) Reconstruction from Energy Decay Curves (EDCs).

The objective of this work is to reconstruct perceptually plausible room impulse responses from energy decay curves using both signal-processing–based and neural network–based approaches.

1)Repository Structure
```
.
├── mushra_gui.py
├── mushra_results.csv
├── output_mushra/
├── output_mushra_room1/
├── output_mushra_room2/
├── stimuli/
└── README.md
```
2)Methodology Overview
Energy Decay Curve Extraction

Energy decay curves are computed from measured or simulated RIRs using backward Schroeder integration.
Noise-floor compensation is applied to prevent infinite decay tails, and all EDCs are normalized before reconstruction.

3)RIR Reconstruction Methods
Stochastic Reconstruction

The stochastic approach reconstructs the RIR fine structure by modulating the deterministic decay envelope with controlled random carriers. The implemented variants include:

Random Sign-Sticky modulation

Velvet noise

4)Hybrid reconstruction combining:

Deterministic direct sound

Sparse early reflections

Spectrally shaped late reverberation

Neural Reconstruction

The neural approach uses a physics-informed conditional generative adversarial network (cGAN).
The EDC is used as a conditioning signal, and the generator output is explicitly constrained by the decay envelope to preserve physical consistency.

5)Perceptual Evaluation (MUSHRA-Style Listening Test)

A custom offline MUSHRA-style listening test was implemented instead of WebMUSHRA.

Test Design

Visible reference

Hidden reference (identical copy of the reference)

Anchor condition (low-pass filtered RIR)

Statistical reconstruction

Neural reconstruction

Listeners rated the basic audio similarity of each stimulus relative to the reference on a scale from 0 to 100.

6)Implementation Details

The listening test was implemented using Python and a graphical user interface.
```
python mushra_gui.py
```
GUI built using Tkinter

Audio playback handled using sounddevice

Ratings stored automatically in CSV format

System identities are hidden from listeners; only the reference label is visible.

Evaluation Metrics
Objective Metrics

Room Impulse Response Mean Squared Error (RIR-MSE)

Pearson correlation coefficient

Log-Spectral Distance (LSD)

Direct-to-Reverberant Ratio (DRR) error

Subjective Metrics

Mean MUSHRA score

Standard deviation across listeners

Separate analysis for Room 1 and Room 2

7)Requirements

The project was developed using Python 3.8 or later.
``` 
numpy
scipy
soundfile
sounddevice
pandas
librosa
matplotlib
tkinter
```
8)Running the MUSHRA Test

Ensure the convolved audio stimuli exist in: 
```
output_mushra_room1/
output_mushra_room2/

```
Run the GUI:
```
python mushra_gui.py 
```
Enter a listener ID and rate all stimuli.

Results are appended automatically to:
```
mushra_results.csv
```
9)Notes

No personally identifiable listener information is stored.

Listener identities are anonymized.

The listening test follows the general recommendations of ITU-R BS.1534.

Intended for academic and reproducible research use










