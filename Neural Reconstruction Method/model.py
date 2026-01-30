import torch
import torch.nn as nn

class RIRGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: Downsamples the EDC condition
        self.enc = nn.Sequential(
            nn.Conv1d(2, 32, 65, padding=32), # 2 chans: EDC + Noise
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, 16, stride=4, padding=6), # Downsample /4
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, 16, stride=4, padding=6), # Downsample /16
            nn.LeakyReLU(0.2)
        )
        
        # Decoder: Upsamples back to time domain
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(128, 64, 16, stride=4, padding=6),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(64, 32, 16, stride=4, padding=6),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 1, 65, padding=32),
            nn.Tanh() # Output -1 to 1
        )

    def forward(self, edc, z):
        # Concatenate EDC condition with Random Noise
        x = torch.cat([edc, z], dim=1) 
        latent = self.enc(x)
        out = self.dec(latent)
        
        # Physics Constraint: Apply the amplitude envelope
        # Convert dB EDC back to linear amplitude
        env = torch.pow(10, edc/20)
        return out * env # Force decay shape

class RIRDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 64, 16, stride=4, padding=6), # Input: RIR + EDC
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, 16, stride=4, padding=6),
            nn.LeakyReLU(0.2),
            nn.Conv1d(128, 256, 16, stride=4, padding=6),
            nn.LeakyReLU(0.2),
            nn.Conv1d(256, 1, 16, stride=4, padding=6),
            # No sigmoid (using Hinge Loss / Least Squares)
        )

    def forward(self, rir, edc):
        x = torch.cat([rir, edc], dim=1)
        return self.net(x)