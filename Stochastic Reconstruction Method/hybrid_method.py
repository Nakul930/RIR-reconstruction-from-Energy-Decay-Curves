import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fft import rfft, irfft
import scipy.signal as signal
import os

# --- 1. SMOOTH NOISE GENERATOR ---
def generate_shaped_noise(N, spectral_slope=2.0):
    """ 
    Generates Shaped Noise. 
    Slope set to 2.0 (Brownian) for maximum smoothness and minimum high-freq hiss.
    """
    white = np.random.randn(N)
    X = rfft(white)
    freqs = np.arange(len(X))
    
    # Filter 1/f^slope (Avoid division by zero with maximum)
    filter_curve = 1 / (np.maximum(freqs, 1.0) ** (spectral_slope / 2.0))
    
    X_shaped = X * filter_curve
    shaped_noise = irfft(X_shaped, n=N)
    
    # Normalize
    return shaped_noise / np.std(shaped_noise)

# --- 2. NOISE GATE ---
def apply_noise_gate(rir, threshold_db=-100):
    """
    Hard Gating.
    Cuts off the signal entirely once it drops below a decibel threshold.
    """
    # Avoid log(0)
    rir_abs = np.abs(rir) + 1e-12
    rir_db = 20 * np.log10(rir_abs)
    peak_db = np.max(rir_db)
    
    # Create a mask where signal is above (Peak - 100dB)
    # This keeps the loud parts and silences the quiet tail
    mask = rir_db > (peak_db + threshold_db)
    
    # Apply mask (boolean to float conversion happens automatically)
    clean_rir = rir * mask
    return clean_rir

# --- 3. MAIN RECONSTRUCTION FUNCTION ---
def generate_ultra_hybrid_rir(edc_path, fs=48000, output_wav="clean_rir.wav", invert_polarity=False):
    """
    Full Ultra-Hybrid Reconstruction with Noise Reduction features.
    """
    # 1. Load EDC
    if not os.path.exists(edc_path):
        print(f"Error: File {edc_path} not found.")
        return None, None
    edc = np.load(edc_path)
    
    # 2. Extract Envelope
    energy_profile = -np.diff(edc, append=0)
    energy_profile = np.maximum(energy_profile, 0)
    envelope = np.sqrt(energy_profile)
    N = len(envelope)

    # 3. Find Peak
    search_win = int(0.1 * fs) 
    peak_idx = np.argmax(envelope[:search_win])
    
    # --- 4. CARRIER GENERATION ---
    # Use the smooth slope defined above
    carrier_late = generate_shaped_noise(N, spectral_slope=2.0)
    carrier_early = np.zeros(N)
    
    # Prime Spacing (Texture for early reflections)
    zone_end = peak_idx + int(0.080 * fs)
    primes = [13, 17, 19, 23] 
    cursor = peak_idx + int(0.003 * fs)
    idx = 0
    while cursor < zone_end:
        step = int(fs / 2000 * primes[idx % len(primes)] / 10)
        cursor += step
        if cursor < N:
            # Deterministic spikes are cleaner than noise
            carrier_early[cursor] = np.random.choice([-1, 1])
        idx += 1

    # Mix Zones
    time_axis = np.arange(N)
    cross_start = peak_idx + int(0.040 * fs)
    cross_width = int(0.020 * fs)
    
    # Logistic sigmoid mask for smooth transition
    mask_late = 1 / (1 + np.exp(-(time_axis - cross_start) / (cross_width / 5)))
    mask_early = 1 - mask_late
    
    combined_carrier = (carrier_early * mask_early) + (carrier_late * mask_late)
    
    # --- 5. SUBTRACTIVE HOLE (DRR Fix) ---
    sinc_width = 15 
    half_width = sinc_width // 2
    start_p = peak_idx - half_width
    end_p = start_p + sinc_width
    
    if start_p >= 0 and end_p < N:
        # Clear exact space
        combined_carrier[start_p:end_p] = 0
        # Soft gap around the pulse to reduce noise interference
        gap_len = int(0.002 * fs)
        combined_carrier[end_p : end_p+gap_len] *= 0.05
        combined_carrier[max(0, start_p-50) : start_p] *= 0.05

    # Apply Envelope to the carrier
    reconstructed_rir = combined_carrier * envelope

    # --- 6. INSERT NARROW PULSE (DRR Winner) ---
    x = np.linspace(-6, 6, sinc_width)
    sinc_pulse = np.sinc(x) * np.blackman(sinc_width)
    
    # Exact Energy Scaling
    pulse_energy = np.sum(sinc_pulse**2)
    target_energy = envelope[peak_idx]**2
    gain = np.sqrt(target_energy / (pulse_energy + 1e-12))
    
    sign = -1.0 if invert_polarity else 1.0
    final_pulse = sinc_pulse * gain * sign
    
    if start_p >= 0 and end_p < N:
        reconstructed_rir[start_p:end_p] += final_pulse

    # --- 7. FILTERING ---
    sos_hp = signal.butter(4, 30, 'hp', fs=fs, output='sos')
    reconstructed_rir = signal.sosfilt(sos_hp, reconstructed_rir)
    sos_lp = signal.butter(4, 17000, 'lp', fs=fs, output='sos')
    reconstructed_rir = signal.sosfilt(sos_lp, reconstructed_rir)

    # --- 8. APPLY NOISE GATE (Clean Tail) ---
    reconstructed_rir = apply_noise_gate(reconstructed_rir, threshold_db=-100)

    # --- 9. VOLUME CALIBRATION (LSD Fix) ---
    peak_val = np.max(np.abs(reconstructed_rir))
    if peak_val > 0:
        target_peak = 0.1 # -20 dB Headroom
        calibration_gain = target_peak / peak_val
        reconstructed_rir *= calibration_gain

    wavfile.write(output_wav, fs, (reconstructed_rir * 32767).astype(np.int16))
    print(f"Saved Clean RIR: {output_wav}")

    return edc, reconstructed_rir

# --- USAGE SECTION ---
# Update these paths to your actual files
edc_file = "sample_edc.npy" 
output_file = "reconstructed_rir.wav"

if __name__ == "__main__":
    original_edc, hybrid_rir = generate_ultra_hybrid_rir(edc_file, output_wav=output_file, invert_polarity=False)

    # --- PLOTTING ---
    if hybrid_rir is not None:
        plt.figure(figsize=(10, 8))
        
        # 1. Pulse Zoom
        plt.subplot(3, 1, 1)
        peak = np.argmax(np.abs(hybrid_rir))
        zoom_s = max(0, peak - 50)
        zoom_e = min(len(hybrid_rir), peak + 50)
        plt.plot(hybrid_rir[zoom_s:zoom_e], 'b-o', markersize=3)
        plt.title("Direct Sound (Clean Sinc Pulse)")
        plt.grid(alpha=0.3)
        
        # 2. Spectrogram
        plt.subplot(3, 1, 2)
        plt.specgram(hybrid_rir, NFFT=1024, Fs=48000, noverlap=512, cmap='inferno')
        plt.title("Spectrogram (Smoother Noise)")
        
        # 3. Full Waveform (To see the Noise Gate)
        plt.subplot(3, 1, 3)
        time_axis = np.linspace(0, len(hybrid_rir)/48000, len(hybrid_rir))
        plt.plot(time_axis, hybrid_rir, color='black', lw=0.5)
        plt.title("Full Waveform (Note the clean tail)")
        plt.xlabel("Time (s)")
        
        plt.tight_layout()
        plt.show()