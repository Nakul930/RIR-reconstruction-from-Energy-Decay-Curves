import torch
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from model import RIRGenerator

# --- CONFIGURATION ---
CHECKPOINT = "checkpoints/gen_49.pth"  # Your trained model
OUTPUT_FILENAME = "reconstructed_rir_neural.wav"

# Choose Input Mode: "SYNTHETIC" or "FILE"
MODE = "FILE" 

# If SYNTHETIC:
TARGET_T60 = 0.8 

# If FILE:
INPUT_EDC_FILE = "sample_edc.npy" # The file you made with rir_to_edc.py
# ---------------------

def generate_rir_from_edc(target_edc_curve):
    """
    Takes a 1D numpy array (EDC in dB) and generates the RIR.
    """
    # 1. Setup Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = RIRGenerator().to(device)
    
    try:
        gen.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    except FileNotFoundError:
        print(f"Error: Could not find model at {CHECKPOINT}")
        return None

    gen.eval()

    # 2. Prepare Input Tensor
    # Model expects shape: [Batch=1, Channel=1, Time=16384]
    edc_tensor = torch.FloatTensor(target_edc_curve).view(1, 1, -1).to(device)
    
    # 3. Create Random Noise
    z = torch.randn_like(edc_tensor)

    # 4. Run the Generator
    with torch.no_grad():
        raw_rir = gen(edc_tensor, z).cpu().squeeze().numpy()

    # 5. Auto-Calibration (Volume Fix)
    gen_energy = raw_rir**2
    gen_edc_db = 10 * np.log10(np.cumsum(gen_energy[::-1])[::-1] + 1e-10)
    
    gap = np.max(target_edc_curve) - np.max(gen_edc_db)
    gain = 10 ** (gap / 20)
    final_rir = raw_rir * gain

    return final_rir

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    
    # A. PREPARE INPUT EDC
    if MODE == "SYNTHETIC":
        print(f"Generating Synthetic RIR (T60={TARGET_T60}s)...")
        fs = 16000
        total_samples = 16384
        t = np.linspace(0, total_samples/fs, total_samples)
        slope = -60.0 / TARGET_T60
        input_edc = slope * t
        input_edc[input_edc < -60] = -60.0
        
    elif MODE == "FILE":
        print(f"Loading Real EDC from {INPUT_EDC_FILE}...")
        try:
            input_edc = np.load(INPUT_EDC_FILE)
            # Ensure Length is 16384
            if len(input_edc) != 16384:
                print(f"Resizing input from {len(input_edc)} to 16384...")
                if len(input_edc) > 16384:
                    input_edc = input_edc[:16384]
                else:
                    input_edc = np.pad(input_edc, (0, 16384 - len(input_edc)), 'edge')
        except FileNotFoundError:
            print("Error: File not found. Run rir_to_edc.py first!")
            exit()

    # B. GENERATE
    generated_audio = generate_rir_from_edc(input_edc)

    # C. SAVE & PLOT (UPDATED)
    if generated_audio is not None:
        sf.write(OUTPUT_FILENAME, generated_audio, 16000)
        print(f"Success! Audio saved to {OUTPUT_FILENAME}")
        
        # --- NEW PLOTTING SECTION ---
        plt.figure(figsize=(10, 8)) # Taller figure to fit two plots
        
        # Plot 1: The EDC Comparison (Physics Check)
        plt.subplot(2, 1, 1)
        plt.plot(input_edc, 'r--', linewidth=2, label="Input EDC (Target)")
        
        # Calc output EDC
        gen_energy = generated_audio**2
        gen_edc_db = 10 * np.log10(np.cumsum(gen_energy[::-1])[::-1] + 1e-10)
        
        plt.plot(gen_edc_db, 'b', alpha=0.7, label="Generated RIR EDC")
        plt.title("Physics Check: Energy Decay Curve")
        plt.ylabel("Energy (dB)")
        plt.ylim([-70, 5])
        plt.legend()
        plt.grid(True)
        
        # Plot 2: The Regenerated Waveform (Visual Check)
        plt.subplot(2, 1, 2)
        plt.plot(generated_audio, 'k', alpha=0.8)
        plt.title("Reconstructed RIR Waveform")
        plt.ylabel("Amplitude")
        plt.xlabel("Samples")
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig("inference_full_check.png")
        print("Detailed plot saved to 'inference_full_check.png'")