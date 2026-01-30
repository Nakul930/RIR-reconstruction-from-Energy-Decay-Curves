import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import soundfile as sf
import glob
from model import RIRGenerator, RIRDiscriminator

# --- Dataset ---
class RIRData(Dataset):
    def __init__(self):
        self.wavs = sorted(glob.glob("data/processed/wavs/*.wav"))
        self.edcs = sorted(glob.glob("data/processed/edcs/*.npy"))
    def __len__(self): return len(self.wavs)
    def __getitem__(self, idx):
        w, _ = sf.read(self.wavs[idx])
        e = np.load(self.edcs[idx])
        return torch.FloatTensor(w).unsqueeze(0), torch.FloatTensor(e).unsqueeze(0)

# --- Config ---
device = "cuda" if torch.cuda.is_available() else "cpu"
loader = DataLoader(RIRData(), batch_size=16, shuffle=True)
gen = RIRGenerator().to(device)
disc = RIRDiscriminator().to(device)
opt_g = optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.9))
opt_d = optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.9))

# def stft_loss(pred, target):
#     p = torch.stft(pred.squeeze(), 1024, return_complex=True)
#     t = torch.stft(target.squeeze(), 1024, return_complex=True)
#     return torch.mean(torch.abs(torch.abs(p)-torch.abs(t)))

def stft_loss(pred, target):
    # Create a Hann window (standard for audio)
    win = torch.hann_window(1024).to(pred.device)
    
    # Apply window during STFT
    p = torch.stft(pred.squeeze(), 1024, return_complex=True, window=win)
    t = torch.stft(target.squeeze(), 1024, return_complex=True, window=win)
    
    return torch.mean(torch.abs(torch.abs(p)-torch.abs(t)))

# --- Loop ---
print("Training Started...")
for epoch in range(50): # 50 Epochs
    for i, (real, edc) in enumerate(loader):
        real, edc = real.to(device), edc.to(device)
        
        # 1. Train Discriminator
        opt_d.zero_grad()
        z = torch.randn_like(real)
        fake = gen(edc, z)
        
        real_score = disc(real, edc)
        fake_score = disc(fake.detach(), edc)
        d_loss = torch.mean((real_score-1)**2) + torch.mean(fake_score**2) # LSGAN Loss
        d_loss.backward()
        opt_d.step()
        
        # 2. Train Generator
        opt_g.zero_grad()
        fake_score2 = disc(fake, edc)
        adv_loss = torch.mean((fake_score2-1)**2)
        spec_loss = stft_loss(fake, real)
        
        g_loss = adv_loss + (100 * spec_loss) # Weight STFT heavily
        g_loss.backward()
        opt_g.step()
        
        if i % 100 == 0:
            print(f"Ep {epoch} Step {i} | D: {d_loss.item():.4f} G: {g_loss.item():.4f}")
            
    # Save per epoch
    torch.save(gen.state_dict(), f"checkpoints/gen_{epoch}.pth")