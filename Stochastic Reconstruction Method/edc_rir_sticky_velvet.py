import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import os

def edc_to_magnitude(edc):
    # Differentiate EDC to get energy, then sqrt for magnitude
    # We use -diff because EDC is a reverse summation (it goes down over time)
    energy_decay = -np.diff(edc, append=0)
    return np.sqrt(np.maximum(energy_decay, 0))

def generate_sticky_velvet_rir(edc_path, density=2000, stickiness=0.80, fs=48000, output_wav="sticky_velvet.wav"):
    """
    Hybrid Method: Velvet Noise sparsity + RSS coherence.
    
    Args:
        density: Pulses per second (sparsity).
        stickiness: Probability (0-1) that the NEXT pulse has the SAME sign as the previous one.
    """
    # 1. Load Data
    if not os.path.exists(edc_path):
        print(f"Error: {edc_path} not found.")
        return None, None

    edc = np.load(edc_path)
    envelope = edc_to_magnitude(edc)
    n_samples = len(envelope)
    
    # 2. Setup Velvet Grid
    # The grid size determines the average pulse rate (density)
    grid_size = int(fs / density)
    velvet_noise = np.zeros(n_samples)
    
    # 3. Initialize Sticky State
    current_sign = 1
    
    # 4. Loop through grid cells (Velvet Logic)
    for k in range(0, n_samples, grid_size):
        # Find window limits
        window_end = min(k + grid_size, n_samples)
        if window_end <= k: break
        
        # A. Position Logic (Standard Velvet)
        # Randomly pick a spot in this grid cell
        window_len = window_end - k
        pulse_pos = np.random.randint(0, window_len)
        
        # B. Sign Logic (RSS Integration)
        # Instead of random choice, we check stickiness
        if np.random.random() > stickiness:
            current_sign *= -1 # Flip sign
        
        # Place the pulse
        velvet_noise[k + pulse_pos] = current_sign

    # 5. Apply Envelope
    reconstructed_rir = velvet_noise * envelope

    # Normalize
    if np.max(np.abs(reconstructed_rir)) > 0:
        reconstructed_rir /= np.max(np.abs(reconstructed_rir))

    # 6. Save Wave File
    wavfile.write(output_wav, fs, (reconstructed_rir * 32767).astype(np.int16))
    print(f"Hybrid RIR saved to: {output_wav}")
    
    return envelope, reconstructed_rir

# --- USAGE ---
edc_file = 'sample_edc.npy' #Replace with your edc
out_wav_file = 'rir_stochastic_edc.wav'
out_plot_file = 'rir_stochastic_plot.png'

# Note: We often lower stickiness slightly for Velvet noise (e.g. 0.80 vs 0.90)
# because the pulses are farther apart in time.
envelope, rir_hybrid = generate_sticky_velvet_rir(
    edc_file, 
    density=2200, 
    stickiness=0.85, 
    fs=48000,
    output_wav=out_wav_file
)

# --- PLOTTING AND SAVING ---
if rir_hybrid is not None:
    time_axis = np.linspace(0, len(rir_hybrid)/48000, len(rir_hybrid))
    
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Full Waveform (To see the decay shape)
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, rir_hybrid, color='steelblue', linewidth=0.5)
    plt.title("Full Reconstructed RIR (Sticky Velvet)")
    plt.ylabel("Amplitude")
    plt.xlabel("Time (s)")
    plt.grid(alpha=0.3)

    # Plot 2: Zoomed Plot (To prove it's Sparse AND Sticky)
    # We look at the first 10ms (approx 480 samples) or 2000 samples
    zoom_samples = 2000 
    plt.subplot(2, 1, 2)
    plt.plot(time_axis[:zoom_samples], rir_hybrid[:zoom_samples], 
             color='crimson', marker='.', linestyle='None', label='Pulses')
    
    # Optional: Plot the envelope on top to show it matches
    plt.plot(time_axis[:zoom_samples], envelope[:zoom_samples], 
             color='black', alpha=0.3, linestyle='--', label='Envelope')
             
    plt.title(f"Zoomed View (First {zoom_samples} samples)")
    plt.ylabel("Amplitude")
    plt.xlabel("Time (s)")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # SAVE PLOT (Must be done before show)
    plt.savefig(out_plot_file, dpi=300)
    print(f"Reconstruction Plot saved to: {out_plot_file}")
    
    plt.show()