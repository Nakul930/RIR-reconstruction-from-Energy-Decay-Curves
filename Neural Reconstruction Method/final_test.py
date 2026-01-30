import torch
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from model import RIRGenerator

# 1. Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
gen = RIRGenerator().to(device)

# LOAD YOUR FINAL MODEL
checkpoint_path = "checkpoints/gen_49.pth" 
try:
    gen.load_state_dict(torch.load(checkpoint_path))
    print(f"Loaded: {checkpoint_path}")
except FileNotFoundError:
    print("Error: Checkpoint not found.")
    exit()

gen.eval()

# 2. Create Target EDC (T60 = 1.0s)
# Linear decay from 0dB down to -60dB
edc_curve = np.linspace(0, -60, 16384)
edc_tensor = torch.FloatTensor(edc_curve).view(1, 1, -1).to(device)
z = torch.randn_like(edc_tensor)

# 3. Generate Raw RIR
print("Generating...")
with torch.no_grad():
    raw_rir = gen(edc_tensor, z).cpu().squeeze().numpy()

# --- THE CALIBRATION FIX ---

# Calculate Energy of Generated RIR
energy = raw_rir**2
# Schroeder Integration
gen_edc = 10 * np.log10(np.cumsum(energy[::-1])[::-1] + 1e-10)

# Calculate the Gap (Peak difference)
target_peak = 0.0 # We want it to start at 0dB
gen_peak = np.max(gen_edc)
gap = target_peak - gen_peak

print(f"Detected Calibration Gap: {gap:.2f} dB")
print("Applying gain correction...")

# Apply Gain (Convert dB to Linear: 10^(dB/20))
gain = 10 ** (gap / 20)
calibrated_rir = raw_rir * gain

# Recalculate EDC for the Calibrated RIR (to prove it worked)
calibrated_energy = calibrated_rir**2
calibrated_edc = 10 * np.log10(np.cumsum(calibrated_energy[::-1])[::-1] + 1e-10)

# 4. Save Final Audio
sf.write("final_rir_r1.wav", calibrated_rir, 16000)
print("Saved: final_calibrated_rir.wav")

# 5. Plot the "Perfect" Graph
plt.figure(figsize=(10, 6))
plt.plot(np.linspace(0, 1, 16384), edc_curve, 'r--', linewidth=2, label="Target EDC (Input)")
plt.plot(np.linspace(0, 1, 16384), calibrated_edc, 'b', alpha=0.8, label="Reconstructed RIR (Calibrated)")

plt.title("Final Reconstruction Accuracy (Epoch 50)")
plt.xlabel("Time (s)")
plt.ylabel("Energy (dB)")
plt.ylim([-70, 5])
plt.legend()
plt.grid(True, which="both", ls="-")
plt.savefig("final_result_plot.png")
print("Saved: final_result_plot.png")