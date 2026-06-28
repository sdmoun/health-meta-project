"""
Analyze the actual distribution of training data.
"""
import numpy as np

# Load preprocessed training data (what the model actually learned from)
X = np.load('data/processed/X.npy')
y = np.load('data/processed/y.npy')
subjects = np.load('data/processed/subjects.npy')

# Get training subjects only
train_mask = np.isin(subjects, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15])
X_train = X[train_mask]

print("Preprocessed Training Data Analysis")
print("=" * 70)
print(f"Shape: {X_train.shape}")
print(f"  Samples: {X_train.shape[0]}")
print(f"  Channels: {X_train.shape[1]} (BVP, EDA, ACC)")
print(f"  Time steps: {X_train.shape[2]}")

print("\nPer-channel statistics (what model learned from):")
for ch, name in enumerate(['BVP', 'EDA', 'ACC']):
    data = X_train[:, ch, :]
    print(f"\n{name}:")
    print(f"  Min:    {data.min():.4f}")
    print(f"  Max:    {data.max():.4f}")
    print(f"  Mean:   {data.mean():.4f}")
    print(f"  Std:    {data.std():.4f}")
    print(f"  Median: {np.median(data):.4f}")
    print(f"  P5:     {np.percentile(data, 5):.4f}")
    print(f"  P95:    {np.percentile(data, 95):.4f}")
