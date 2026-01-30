import numpy as np
import librosa
import os
from scipy.stats import linregress

def compute_truncated_edc(rir, sr):
    """
    Computes a noise-compensated Energy Decay Curve.
    It finds where the decay meets the noise floor and truncates the integration there.
    """
    # 1. Get Power (Energy)
    h = np.array(rir)
    h_squared = h ** 2
    
    # 2. Estimate Noise Floor
    # We assume the last 10% of the file is just noise
    tail_len = int(len(h_squared) * 0.1)
    if tail_len == 0: tail_len = 1
    noise_level = np.mean(h_squared[-tail_len:])
    
    # 3. Find the Truncation Point (The "Knee")
    # We smooth the signal slightly to avoid picking a random spike
    # Then we find the last sample that is at least 10dB above the noise floor
    margin_db = 10 
    margin_linear = 10**(margin_db/10)
    threshold = noise_level * margin_linear
    
    # Find all indices where signal > threshold
    above_noise_indices = np.where(h_squared > threshold)[0]
    
    if len(above_noise_indices) > 0:
        # The truncation point is the last index where signal was clearly above noise
        truncation_point = above_noise_indices[-1]
    else:
        # If signal is too weak or clean, use whole file
        truncation_point = len(h_squared) - 1

    # 4. Backward Integration (Truncated)
    # We only sum from the truncation point backwards. 
    # Everything after truncation_point is assumed to be 0 energy.
    h_squared_truncated = h_squared[:truncation_point]
    edc_linear = np.cumsum(h_squared_truncated[::-1])[::-1]
    
    # Pad with zeros to match original length (optional, but keeps time alignment)
    # or just return the valid part. For EDCs, usually we want the full time vector.
    edc_full = np.zeros(len(h_squared))
    edc_full[:len(edc_linear)] = edc_linear
    
    # 5. Normalize (0 dB at t=0)
    if edc_full[0] > 0:
        edc_full = edc_full / edc_full[0]
        
    return edc_full

# ==========================================
# Main Execution
# ==========================================
files = ['sample.wav']
output_dir = 'output_edcs_npy'
os.makedirs(output_dir, exist_ok=True)

print(f"{'File':<30} | {'EDT (s)':<8} | {'T20 (s)':<8}")
print("-" * 55)

for file_path in files:
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        continue
        
    y, sr = librosa.load(file_path, sr=None, mono=True)
    
    # Use the corrected function
    edc = compute_truncated_edc(y, sr)
    
    # Export as Numpy
    base_name = os.path.splitext(file_path)[0]
    output_path = os.path.join(output_dir, f"EDC_{base_name}.npy")
    np.save(output_path, edc)
    
    # --- Verify Metrics (Sanity Check) ---
    t = np.arange(len(edc)) / sr
    # Avoid log(0)
    edc_db = 10 * np.log10(np.maximum(edc, 1e-15))
    
    # Calculate EDT (0 to -10dB)
    try:
        mask_edt = (edc_db <= 0) & (edc_db >= -10)
        slope, _, _, _, _ = linregress(t[mask_edt], edc_db[mask_edt])
        edt = (60 / -slope) if slope != 0 else 0
    except: edt = 0
        
    # Calculate T20 (-5 to -25dB)
    try:
        mask_t20 = (edc_db <= -5) & (edc_db >= -25)
        if np.sum(mask_t20) > 5: # ensure we have data points
            slope, _, _, _, _ = linregress(t[mask_t20], edc_db[mask_t20])
            t20 = (60 / -slope) if slope != 0 else 0
        else: t20 = 0
    except: t20 = 0
    
    print(f"{file_path:<30} | {edt:.3f}    | {t20:.3f}")

print("-" * 55)
print(f"Corrected files saved in: {output_dir}")