import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import os

# --- CONFIGURATION ---
INPUT_WAV = "sample.wav"  # <--- Change this to your file
OUTPUT_FILENAME = "extracted_edc_r1.npy"
TARGET_LEN = 16384 # Standard length for your model

def calculate_robust_edc(file_path):
    print(f"Processing {file_path}...")
    
    # 1. Load Audio
    try:
        audio, fs = sf.read(file_path)
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

    # 2. Force Mono
    if len(audio.shape) > 1:
        audio = audio[:, 0]

    # 3. Standardize Length (Crop or Pad)
    if len(audio) > TARGET_LEN:
        # Find peak to center the crop
        peak_idx = np.argmax(np.abs(audio))
        start = max(0, peak_idx - 100) # Keep a bit of pre-delay
        end = start + TARGET_LEN
        
        if end > len(audio):
            audio = np.pad(audio, (0, end - len(audio)))
            audio = audio[start:]
        else:
            audio = audio[start:end]
    else:
        # Pad with zeros
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))

    # 4. Normalize Audio
    audio = audio / (np.max(np.abs(audio)) + 1e-9)

    # --- MATH STARTS HERE ---
    
    # 5. Calculate Energy
    energy = audio**2
    
    # 6. Noise Compensation (Critical for Real RIRs)
    # Estimate noise floor from the last 10% of samples
    tail_len = int(len(energy) * 0.1)
    noise_floor = np.mean(energy[-tail_len:])
    
    # Subtract noise
    energy_sub = energy - noise_floor
    energy_sub[energy_sub < 0] = 0 # Remove negatives
    
    # 7. Schroeder Integration (The EDC Math)
    # Cumulative sum from end to start
    edc = np.cumsum(energy_sub[::-1])[::-1]
    
    # 8. Normalize & Log
    if np.max(edc) > 0:
        edc = edc / np.max(edc)
    
    edc_db = 10 * np.log10(edc + 1e-10)
    
    # Clip at -60dB (Standard T60 floor)
    edc_db[edc_db < -60] = -60.0
    
    return edc_db, audio

# --- MAIN ---
if __name__ == "__main__":
    
    # 1. Run Calculation
    result = calculate_robust_edc(INPUT_WAV)
    
    if result is not None:
        edc_db, processed_audio = result
        
        # 2. Save as .npy (Input for your Inference Script)
        np.save(OUTPUT_FILENAME, edc_db)
        print(f"Success! Saved EDC to: {OUTPUT_FILENAME}")
        
        # 3. Visualization Check
        plt.figure(figsize=(10, 6))
        
        # Plot the Original Audio (Amplitude)
        plt.subplot(2, 1, 1)
        plt.plot(processed_audio)
        plt.title("Processed RIR (Time Domain)")
        plt.grid(True)
        
        # Plot the Extracted EDC
        plt.subplot(2, 1, 2)
        plt.plot(edc_db, 'r', linewidth=2)
        plt.title("Extracted EDC (dB)")
        plt.ylabel("Energy (dB)")
        plt.xlabel("Samples")
        plt.ylim([-70, 5])
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig("check_edc_extraction.png")
        print("Saved plot to 'check_edc_extraction.png'")