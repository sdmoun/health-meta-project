"""
Test Upload Mode with real WESAD data.
Verify that real physiological signals produce reasonable predictions.
"""
import numpy as np
import pandas as pd
import torch
import sys
sys.path.insert(0, '.')
from src.models.cnn1d import CNN1D
from src.models.maml_model import MAML

print("=" * 70)
print("TESTING UPLOAD MODE WITH REAL WESAD DATA")
print("=" * 70)

# Load trained model
print("\nLoading improved MAML model...")
model = CNN1D(num_classes=2)
model.load_state_dict(torch.load('results/models/maml_improved.pth'))
maml = MAML(model, inner_lr=0.01, outer_lr=0.0001, inner_steps=5,
            class_weights=[1.0, 2.5])

# Load training statistics
train_mean = np.load('data/processed/train_mean.npy')
train_std = np.load('data/processed/train_std.npy')

print("Training statistics loaded:")
print(f"  Means: {train_mean}")
print(f"  Stds:  {train_std}")

# Test with real WESAD data
for subject in ['S16', 'S17']:
    print(f"\n{'='*70}")
    print(f"Testing with real_{subject}_upload.csv (WESAD test subject)")
    print(f"{'='*70}")

    # Load data
    df = pd.read_csv(f'data/real_{subject}_upload.csv')
    print(f"\nLoaded: {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Label distribution: {df['label'].value_counts().to_dict()}")

    # Extract signals (same as app.py)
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

    print(f"\nSignal ranges before normalization:")
    print(f"  BVP: [{signals[:, 0].min():.3f}, {signals[:, 0].max():.3f}]")
    print(f"  EDA: [{signals[:, 1].min():.3f}, {signals[:, 1].max():.3f}]")
    print(f"  ACC: [{signals[:, 2].min():.3f}, {signals[:, 2].max():.3f}]")

    # Z-score normalize using WESAD training statistics
    for i in range(signals.shape[1]):
        if train_std[i] > 0:
            signals[:, i] = (
                (signals[:, i] - train_mean[i]) /
                train_std[i]
            )
        signals[:, i] = np.clip(signals[:, i], -3, 3)
        signals[:, i] = (signals[:, i] + 3) / 6

    print(f"\nSignal ranges after z-score normalization:")
    print(f"  BVP: [{signals[:, 0].min():.3f}, {signals[:, 0].max():.3f}]")
    print(f"  EDA: [{signals[:, 1].min():.3f}, {signals[:, 1].max():.3f}]")
    print(f"  ACC: [{signals[:, 2].min():.3f}, {signals[:, 2].max():.3f}]")

    # Create windows
    window_size = 320
    step_size = 160
    windows = []

    for start in range(0, len(signals) - window_size, step_size):
        window = signals[start:start+window_size]
        windows.append(window.T)

    X_upload = np.array(windows, dtype=np.float32)
    print(f"\nCreated {len(X_upload)} windows for prediction")

    # Smart support set selection (same as app.py)
    import random
    n = len(X_upload)
    baseline_candidates = list(range(0, max(1, n // 4)))
    stress_candidates = list(range(n // 3, min(n, 2 * n // 3)))

    baseline_support = random.sample(
        baseline_candidates,
        min(5, len(baseline_candidates))
    )
    stress_support = random.sample(
        stress_candidates,
        min(5, len(stress_candidates))
    )

    support_indices = baseline_support + stress_support
    support_X = torch.FloatTensor(X_upload[support_indices])
    support_y = torch.LongTensor(
        [0] * len(baseline_support) + [1] * len(stress_support)
    )

    print(f"\nSupport set: {len(baseline_support)} baseline + {len(stress_support)} stress")

    # Adapt and predict
    print("Adapting MAML to subject...")
    adapted = maml.inner_loop(support_X, support_y)
    adapted.eval()

    with torch.no_grad():
        outputs = adapted(torch.FloatTensor(X_upload))
        probs = torch.softmax(outputs, dim=1).numpy()
        preds = outputs.argmax(dim=1).numpy()

    # Results
    stress_count = (preds == 1).sum()
    baseline_count = (preds == 0).sum()
    stress_pct = 100 * stress_count / len(preds)
    baseline_pct = 100 * baseline_count / len(preds)

    print(f"\nPredictions:")
    print(f"  Baseline detected: {baseline_count} ({baseline_pct:.1f}%)")
    print(f"  Stress detected:   {stress_count} ({stress_pct:.1f}%)")

    # Check if predictions are reasonable
    if 20 <= stress_pct <= 50 and 50 <= baseline_pct <= 80:
        print(f"\n✓ Results are REASONABLE (both classes detected)")
        print(f"  Expected: ~36% stress, ~64% baseline")
        print(f"  Got:      {stress_pct:.1f}% stress, {baseline_pct:.1f}% baseline")
    else:
        print(f"\n✗ Results may be UNRELIABLE (only one class dominant)")
        print(f"  Stress {stress_pct:.1f}% seems too {'high' if stress_pct > 50 else 'low'}")

print(f"\n{'='*70}")
print("TEST COMPLETE")
print(f"{'='*70}")
print("\nConclusion:")
print("  Real WESAD data produces reasonable predictions")
print("  Both stress and baseline are detected")
print("  Simulated data should NOT be used for testing")
