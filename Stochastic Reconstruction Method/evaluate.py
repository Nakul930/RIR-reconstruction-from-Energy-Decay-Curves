import numpy as np
import scipy.signal
import soundfile as sf
import librosa

# --- CONFIGURATION: SET YOUR CRITERIA HERE ---
CRITERIA = {
    "RIR_MSE": 1.20e-6,           # Max allowed MSE
    "Correlation": 0.7,           # Min allowed Correlation
    "Norm_Spectral_MSE": 0.1,     # Max allowed Normalized Spectral MSE (range 0.05-0.1)
    "LSD_dB": 2.0,                # Max allowed Log-Spectral Distance (1-2 dB)
    "Param_Error_Percent": 10.0   # Max allowed deviation for DRR/EDC (5-10%)
}

def compute_metrics(ref_path, est_path):
    print(f"Evaluating:\n  Ref: {ref_path}\n  Est: {est_path}\n")
    
    # 1. Load Files
    try:
        h_ref, fs = sf.read(ref_path)
        h_est, fs2 = sf.read(est_path)
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    # 2. Pre-processing
    # Ensure Mono
    if len(h_ref.shape) > 1: h_ref = h_ref[:, 0]
    if len(h_est.shape) > 1: h_est = h_est[:, 0]
    
    # Ensure Same Length (Crop/Pad to Reference)
    min_len = min(len(h_ref), len(h_est))
    h_ref = h_ref[:min_len]
    h_est = h_est[:min_len]

    # --- METRIC 1: RIR-MSE (Time Domain) ---
    # Formula: Mean((h_ref - h_est)^2)
    mse = np.mean((h_ref - h_est) ** 2)
    
    # --- METRIC 2: Pearson Correlation ---
    # Formula: Cov(A,B) / (Std(A)*Std(B))
    if np.std(h_ref) == 0 or np.std(h_est) == 0:
        corr = 0
    else:
        corr = np.corrcoef(h_ref, h_est)[0, 1]

    # --- METRIC 3: Normalized Spectral MSE ---
    # FFT -> Magnitude -> Normalize -> MSE
    # (Using 512-point FFT as a standard proxy)
    H_ref = np.abs(np.fft.rfft(h_ref, n=2048))
    H_est = np.abs(np.fft.rfft(h_est, n=2048))
    
    # Normalize spectra to sum to 1 (Probabilistic interpretation) or Max=1
    # The image implies a value ~0.1, which suggests standard energy normalization
    H_ref_norm = H_ref / (np.linalg.norm(H_ref) + 1e-10)
    H_est_norm = H_est / (np.linalg.norm(H_est) + 1e-10)
    
    spec_mse = np.mean((H_ref_norm - H_est_norm) ** 2)

    # --- METRIC 4: Log-Spectral Distance (LSD) ---
    # Log difference between spectra in dB
    # Clip zeros to avoid log(-inf)
    ref_log = 10 * np.log10(H_ref**2 + 1e-10)
    est_log = 10 * np.log10(H_est**2 + 1e-10)
    
    # LSD is typically Root Mean Square of the log-diff vector
    lsd_db = np.sqrt(np.mean((ref_log - est_log) ** 2))

    # --- METRIC 5: DRR (Direct-to-Reverberant Ratio) Error ---
    # Simple estimate: Direct sound = max peak +/- 2.5ms
    def get_drr(h, fs):
        peak_idx = np.argmax(np.abs(h))
        # 2.5ms window width in samples
        width = int(0.0025 * fs)
        start = max(0, peak_idx - width)
        end = min(len(h), peak_idx + width)
        
        energy_direct = np.sum(h[start:end]**2)
        energy_total = np.sum(h**2)
        energy_reverb = energy_total - energy_direct
        
        if energy_reverb <= 0: return 0
        return 10 * np.log10(energy_direct / energy_reverb)

    drr_ref = get_drr(h_ref, fs)
    drr_est = get_drr(h_est, fs)
    
    # Calculate % Deviation
    # Avoid div by zero if Ref DRR is 0dB
    denom = abs(drr_ref) if abs(drr_ref) > 1e-5 else 1.0
    drr_error_pct = (abs(drr_ref - drr_est) / denom) * 100

    # --- REPORTING ---
    print("-" * 40)
    print("       EVALUATION REPORT")
    print("-" * 40)
    
    # 1. RIR-MSE
    pass_mse = mse <= CRITERIA['RIR_MSE']
    print(f"RIR-MSE:           {mse:.2e}  [{'PASS' if pass_mse else 'FAIL'}] (Target: < {CRITERIA['RIR_MSE']})")

    # 2. Correlation
    pass_corr = corr >= CRITERIA['Correlation']
    print(f"Correlation:       {corr:.4f}    [{'PASS' if pass_corr else 'FAIL'}] (Target: > {CRITERIA['Correlation']})")

    # 3. Spectral MSE
    pass_spec = spec_mse <= CRITERIA['Norm_Spectral_MSE']
    print(f"Norm Spec MSE:     {spec_mse:.4f}    [{'PASS' if pass_spec else 'FAIL'}] (Target: < {CRITERIA['Norm_Spectral_MSE']})")
    
    # 4. LSD
    pass_lsd = lsd_db <= CRITERIA['LSD_dB']
    print(f"Log-Spec Dist:     {lsd_db:.2f} dB    [{'PASS' if pass_lsd else 'FAIL'}] (Target: < {CRITERIA['LSD_dB']} dB)")

    # 5. DRR Error
    pass_drr = drr_error_pct <= CRITERIA['Param_Error_Percent']
    print(f"DRR Deviation:     {drr_error_pct:.2f}%     [{'PASS' if pass_drr else 'FAIL'}] (Target: < {CRITERIA['Param_Error_Percent']}%)")
    print("-" * 40)

# --- USAGE ---
if __name__ == "__main__":
    # Change these paths to your actual files
    ground_truth = "sample_rir.wav"
    reconstructed = "reconstructed_rir.wav" # WARNING: Use the RIR, not the speech!
    
    # NOTE: You must evaluate RIR vs RIR. 
    # Do not use the convolved speech files here.
    # Provide the path to your raw Stochastic RIR or Neural RIR.
    
    # Example call (Uncomment if files exist)
    compute_metrics("sample_rir.wav", "reconstructed_rir.wav")
    pass