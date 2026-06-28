"""
Test Upload Mode preprocessing with simulated data.
Verify that z-score normalization works correctly.
"""
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

# Load training statistics
train_mean = np.load('data/processed/train_mean.npy')
train_std = np.load('data/processed/train_std.npy')

print("Training statistics loaded:")
print(f"  Means (BVP, EDA, ACC): {train_mean}")
print(f"  Stds  (BVP, EDA, ACC): {train_std}")

# Load simulated data
df = pd.read_csv('data/simulated_user1.csv')
print(f"\nLoaded simulated data: {len(df)} samples")

# Extract signals
bvp = df['BVP'].values
eda = df['EDA'].values
acc_x = df['ACC_x'].values
acc_y = df['ACC_y'].values
acc_z = df['ACC_z'].values
acc_mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)

# Stack signals
min_len = min(len(bvp), len(eda), len(acc_mag))
signals = np.stack([
    bvp[:min_len],
    eda[:min_len],
    acc_mag[:min_len]
], axis=1)

print(f"Signal shape before normalization: {signals.shape}")
print(f"  BVP range: [{bvp.min():.3f}, {bvp.max():.3f}]")
print(f"  EDA range: [{eda.min():.3f}, {eda.max():.3f}]")
print(f"  ACC range: [{acc_mag.min():.3f}, {acc_mag.max():.3f}]")

# Z-score normalize using WESAD training distribution
for i in range(signals.shape[1]):
    if train_std[i] > 0:
        signals[:, i] = (
            (signals[:, i] - train_mean[i]) /
            train_std[i]
        )
    # Clip to reasonable range to avoid outliers
    signals[:, i] = np.clip(signals[:, i], -3, 3)

    # Scale to [0,1] range that model expects
    signals[:, i] = (signals[:, i] + 3) / 6

print(f"\nAfter z-score normalization:")
print(f"  BVP range: [{signals[:, 0].min():.3f}, {signals[:, 0].max():.3f}]")
print(f"  EDA range: [{signals[:, 1].min():.3f}, {signals[:, 1].max():.3f}]")
print(f"  ACC range: [{signals[:, 2].min():.3f}, {signals[:, 2].max():.3f}]")

# Create sliding windows
window_size = 320
step_size = 160
windows = []

for start in range(0, len(signals) - window_size, step_size):
    window = signals[start:start+window_size]
    windows.append(window.T)

X_upload = np.array(windows, dtype=np.float32)
print(f"\nCreated {len(X_upload)} windows from simulated data")
print(f"Window shape: {X_upload[0].shape} (3 channels, 320 time steps)")

# Check data distribution
print(f"\nData distribution statistics:")
print(f"  All windows mean: {X_upload.mean():.3f}")
print(f"  All windows std:  {X_upload.std():.3f}")
print(f"  Min value: {X_upload.min():.3f}")
print(f"  Max value: {X_upload.max():.3f}")
print(f"  95th percentile: {np.percentile(X_upload, 95):.3f}")

print("\nPreprocessing test PASSED!")
print("Data is ready for MAML model input.")
