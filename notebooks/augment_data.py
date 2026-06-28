"""
Generate augmented balanced dataset for stress detection.
Run from repo root: python notebooks/augment_data.py
"""
import sys
import os
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data.augmentor import augment_stress_windows, save_balanced_data

# Load original processed data
data_dir = 'data/processed'
X = np.load(os.path.join(data_dir, 'X.npy'))
y = np.load(os.path.join(data_dir, 'y.npy'))
subjects = np.load(os.path.join(data_dir, 'subjects.npy'))

print(f"Loaded original data:")
print(f"  X shape: {X.shape}")
print(f"  y shape: {y.shape}")
print(f"  subjects shape: {subjects.shape}")
print()

# Count original imbalance
baseline_count = (y == 0).sum()
stress_count = (y == 1).sum()
print(f"Class distribution (original):")
print(f"  Baseline: {baseline_count}")
print(f"  Stress:   {stress_count}")
print()

# Augment to balance at baseline level
X_balanced, y_balanced, subjects_balanced = augment_stress_windows(
    X, y, subjects,
    target_stress_count=baseline_count
)

# Save
save_balanced_data(X_balanced, y_balanced, subjects_balanced, output_dir=data_dir)

print("\nAugmentation complete!")
