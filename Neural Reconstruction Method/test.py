import torch
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from model import RIRGenerator

# 1. Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
gen = RIRGenerator().to(device)

# --- CRITICAL: UPDATE THIS PATH TO MATCH YOUR FILE ---
checkpoint_path = "checkpoints/gen_49.pth" 

try:
    gen.load_state_dict(torch.load(checkpoint_path))
    print(f"Successfully loaded: {checkpoint_path}")
except FileNotFoundError:
    print(f"\nERROR: Could not find '{checkpoint_path}'")
    print("Please check the 'checkpoints' folder and update the path in line 13.")
    exit()

gen.eval()

# 2. Create Artificial EDC (The Input Condition)
# We create a linear decay from 0dB to -60dB (Standard T60 decay)
edc_curve = np.linspace(0, -60, 16384)
edc_tensor = torch.FloatTensor(edc_curve).view(1, 1, -1).to(device)
z = torch.randn_like(edc_tensor) # Random noise

# 3. Generate the RIR
print("Generating RIR...")
with torch.no_grad():
    generated_rir = gen(edc_tensor, z).cpu().squeeze().numpy()

# 4. Save Audio
sf.write("generated_rir.wav", generated_rir, 16000)
print("Saved: generated_rir.wav")

# --- NEW PART: PLOTTING THE CHECK ---

# 5. Calculate the EDC of the generated audio to see if it matches
# (Square -> Integrate -> Log)
energy = generated_rir**2
generated_edc_linear = np.cumsum(energy[::-1])[::-1]
generated_edc_linear = generated_edc_linear / (np.max(generated_edc_linear) + 1e-9)
generated_edc_db = 10 * np.log10(generated_edc_linear + 1e-10)

# 6. Draw the Plot
plt.figure(figsize=(10, 5))
# Target (Red Dashed)
plt.plot(np.linspace(0, 1, 16384), edc_curve, 'r--', linewidth=2, label="Target (Input)")
# Generated (Blue)
plt.plot(np.linspace(0, 1, 16384), generated_edc_db, 'b', alpha=0.7, label="Generated Output")

plt.title(f"Reconstruction Accuracy (Checkpoint: {checkpoint_path})")
plt.xlabel("Time (s)")
plt.ylabel("Energy (dB)")
plt.ylim([-70, 5])
plt.legend()
plt.grid(True)

# 7. Save Image
plt.savefig("result_check.png")
print("Saved: result_check.png")