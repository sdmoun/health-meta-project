"""
Export real WESAD subjects as CSV files for upload mode testing.
Uses real physiological signals instead of simulated data.
Run from repo root: python notebooks/export_wesad_csv.py
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from src.data.loader import load_subject

print("Exporting real WESAD data for upload mode testing...\n")

for subject_id in ['S2', 'S3', 'S16', 'S17']:
    print(f"Processing {subject_id}...", end=' ')

    try:
        subject = load_subject(f'data/WESAD/{subject_id}')

        # Extract signals
        bvp = subject['BVP']
        eda = scipy_signal.resample(subject['EDA'], len(bvp))
        acc = subject['ACC']
        acc_x = scipy_signal.resample(acc[:, 0], len(bvp))
        acc_y = scipy_signal.resample(acc[:, 1], len(bvp))
        acc_z = scipy_signal.resample(acc[:, 2], len(bvp))

        # Labels aligned to BVP length
        labels = scipy_signal.resample(
            subject['labels'].astype(float), len(bvp)
        )
        labels = np.round(labels).astype(int)

        # Time in seconds (assuming 64Hz sampling)
        t = np.linspace(0, len(bvp) / 64, len(bvp))

        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': t,
            'BVP': bvp,
            'EDA': eda,
            'ACC_x': acc_x,
            'ACC_y': acc_y,
            'ACC_z': acc_z,
            'label': labels
        })

        # Keep only baseline (1) and stress (2)
        df = df[df['label'].isin([1, 2])]

        # Save to CSV
        path = f'data/real_{subject_id}_upload.csv'
        df.to_csv(path, index=False)

        # Print statistics
        baseline_count = (df['label'] == 1).sum()
        stress_count = (df['label'] == 2).sum()
        print(f"Saved {len(df)} samples")
        print(f"  Baseline: {baseline_count} ({100*baseline_count/len(df):.1f}%)")
        print(f"  Stress:   {stress_count} ({100*stress_count/len(df):.1f}%)")
        print()

    except Exception as e:
        print(f"Error: {e}")
        print()

print("Export complete!")
print("\nFiles created:")
print("  data/real_S2_upload.csv  (training subject)")
print("  data/real_S3_upload.csv  (training subject)")
print("  data/real_S16_upload.csv (TEST SUBJECT - use this)")
print("  data/real_S17_upload.csv (TEST SUBJECT - use this)")
print("\nRecommendation: Use S16 or S17 (test subjects)")
