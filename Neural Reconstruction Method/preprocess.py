import numpy as np
import soundfile as sf
import os
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt

# --- CONFIG ---
SOURCE_FOLDER = "data/real_rirs_raw"  # <--- PUT YOUR WAVS HERE
OUTPUT_DIR = "data/processed"
RIR_LEN = 16384   # Approx 1 sec at 16kHz
FS_TARGET = 16000 

def robust_edc(rir):
    """Calculates EDC with noise floor subtraction for real audio."""
    energy = rir**2
    # Estimate noise from last 10% of file
    noise_floor = np.mean(energy[int(len(energy)*0.9):])
    energy_sub = energy - noise_floor
    energy_sub[energy_sub < 0] = 0 # Remove negative energy
    
    # Schroeder Integration
    edc = np.cumsum(energy_sub[::-1])[::-1]
    
    # Normalize & Log
    if np.max(edc) > 0:
        edc = edc / np.max(edc)
    edc_db = 10 * np.log10(edc + 1e-10)
    
    # Clip tail at -60dB (standard T60 floor)
    edc_db[edc_db < -60] = -60.0
    return edc_db

# --- MAIN ---
files = glob.glob(f"{SOURCE_FOLDER}/*.wav")
print(f"Found {len(files)} files.")

for i, fpath in enumerate(tqdm(files)):
    try:
        # Load
        x, fs = sf.read(fpath)
        if len(x.shape) > 1: x = x[:,0] # Mono
        
        # Resample logic (simplified)
        # Note: If your data is 44.1k, use librosa.resample here
        
        # Crop/Pad to RIR_LEN
        if len(x) > RIR_LEN:
            peak = np.argmax(np.abs(x))
            start = max(0, peak - 50) # Keep 50 samples pre-delay
            x = x[start : start+RIR_LEN]
            if len(x) < RIR_LEN: x = np.pad(x, (0, RIR_LEN-len(x)))
        else:
            x = np.pad(x, (0, RIR_LEN - len(x)))
            
        # Normalize
        x = x / (np.max(np.abs(x)) + 1e-9)
        
        # Compute EDC
        edc = robust_edc(x)
        
        # Save
        sf.write(f"{OUTPUT_DIR}/wavs/{i:05d}.wav", x, FS_TARGET)
        np.save(f"{OUTPUT_DIR}/edcs/{i:05d}.npy", edc)
        
        # Debug Plot (First 5 only)
        if i < 5:
            plt.plot(edc)
            plt.ylim([-70, 5])
            plt.savefig(f"data/debug_plots/check_{i}.png")
            plt.close()
            
    except Exception as e:
        print(f"Error {fpath}: {e}")