"""
Compute WESAD training data statistics for z-score normalization.
This ensures uploaded data is normalized using training distribution.
Run from repo root: python notebooks/compute_train_stats.py
"""
import numpy as np

# Load training data
X = np.load('data/processed/X.npy')
subjects = np.load('data/processed/subjects.npy')

# Use only training subjects (2-15, excluding 12)
train_mask = np.isin(subjects, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15])
X_train = X[train_mask]

print(f"Training data shape: {X_train.shape}")
print(f"  Samples: {X_train.shape[0]}")
print(f"  Channels: {X_train.shape[1]}")
print(f"  Time steps: {X_train.shape[2]}")

# Compute per-channel statistics
# X_train shape: (N, 3, 320)
# Channel 0 = BVP, Channel 1 = EDA, Channel 2 = ACC-magnitude
train_mean = X_train.mean(axis=(0, 2))  # shape (3,)
train_std = X_train.std(axis=(0, 2))    # shape (3,)

print("\nPer-channel statistics:")
print(f"  Channel means (BVP, EDA, ACC): {train_mean}")
print(f"  Channel stds  (BVP, EDA, ACC): {train_std}")

# Save statistics
np.save('data/processed/train_mean.npy', train_mean)
np.save('data/processed/train_std.npy', train_std)

print("\nSaved to:")
print("  data/processed/train_mean.npy")
print("  data/processed/train_std.npy")
