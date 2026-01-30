import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

def edc_to_magnitude(edc):
    """
    Converts EDC curve to a Magnitude Envelope.
    Formula: Eq (4) and (5) in the paper.
    """
    # Differentiate EDC to get energy per sample (flipped sign)
    # d[n] = -(EDC[n+1] - EDC[n])
    energy_decay = -np.diff(edc, append=0) 
    
    # Square root to go from Energy -> Magnitude (Volume)
    # h_mag[n] = sqrt(max(d[n], 0))
    magnitude = np.sqrt(np.maximum(energy_decay, 0))
    return magnitude

def generate_rss_rir(edc_path, stickiness=0.90, fs=48000, output_wav="rss_rir.wav"):
    """
    Reconstructs RIR using Random Sign-Sticky (RSS) method.
    
    Args:
        edc_path (str): Path to .npy EDC file.
        stickiness (float): Probability of keeping previous sign (0.7 - 0.95)[cite: 119].
                            Paper uses 0.90.
    """
    # 1. Load EDC
    try:
        edc = np.load(edc_path)
    except FileNotFoundError:
        print(f"Error: File {edc_path} not found.")
        return None, None

    # 2. Extract Magnitude Envelope
    envelope = edc_to_magnitude(edc)
    n_samples = len(envelope)

    # 3. Generate Sticky Signs [cite: 116, 117]
    # "Each sample has a 90% probability of retaining the polarity of the previous one"
    signs = np.zeros(n_samples)
    current_sign = 1 # Start positive
    
    # We use a random array to decide when to flip
    # If flip_decisions[i] > stickiness, we flip.
    flip_decisions = np.random.rand(n_samples)
    
    for i in range(n_samples):
        if flip_decisions[i] > stickiness:
            current_sign *= -1 # Flip polarity
        signs[i] = current_sign

    # 4. Apply Signs to Envelope
    reconstructed_rir = envelope * signs

    # Normalize to -1.0 to 1.0 (Standard Audio Range)
    max_val = np.max(np.abs(reconstructed_rir))
    if max_val > 0:
        reconstructed_rir = reconstructed_rir / max_val

    # 5. Export to WAV
    wavfile.write(output_wav, fs, (reconstructed_rir * 32767).astype(np.int16))
    print(f"RSS RIR saved to: {output_wav}")
    
    return envelope, reconstructed_rir

# --- USAGE ---
edc_file = 'sample_edc.npy' #Replace with your EDC path 
output_file = 'reconstructed_rss_wave.wav'

# Run the reconstruction
envelope, rir_rss = generate_rss_rir(edc_file, stickiness=0.90, output_wav=output_file)

# --- PLOTTING ---
if rir_rss is not None:
    time_axis = np.linspace(0, len(rir_rss)/48000, len(rir_rss))
    
    plt.figure(figsize=(10, 6))
    
    # Plot 1: The RSS Waveform
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, rir_rss, color='green', linewidth=0.5, alpha=0.8)
    plt.title(f"Random Sign-Sticky RIR (Stickiness=0.90)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(alpha=0.3)
    
    # Plot 2: Zoom in to see the 'Stickiness' (Frequency content)
    # You should see blocks of positive/negative rather than chaotic switching
    plt.subplot(2, 1, 2)
    zoom_samples = 1000 # Zoom into just 1000 samples (approx 20ms)
    plt.step(time_axis[:zoom_samples], rir_rss[:zoom_samples], color='green', where='mid')
    plt.title("Zoomed View (Shows Coherence/Stickiness)")
    plt.xlabel("Time (s)")
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()