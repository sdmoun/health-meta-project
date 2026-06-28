"""
Export real WESAD subjects as CSV using PREPROCESSED data.
This ensures consistency with training data distribution.
Run from repo root: python notebooks/export_wesad_preprocessed_csv.py
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from src.data.loader import load_subject
from src.data.preprocessor import process_subject

print("Exporting PREPROCESSED WESAD data for upload mode testing...\n")

for subject_id in ['S2', 'S3', 'S16', 'S17']:
    print(f"Processing {subject_id}...", end=' ')

    try:
        # Load raw subject
        subject_data = load_subject(f'data/WESAD/{subject_id}')

        # Apply preprocessing (matches training exactly)
        X, y, subject_ids = process_subject(subject_data)

        # X shape: (N, 3, 320) - windows of preprocessed signals
        # y shape: (N,) - labels (0=baseline, 1=stress)

        # Flatten to per-sample data
        # For CSV, we need individual samples, not windows
        # Create output by taking center of each window

        samples = []
        labels = []

        for window_idx, (window, label) in enumerate(zip(X, y)):
            # Window shape: (3, 320)
            # Take the middle time step as representative
            center_idx = 160  # middle of 320
            sample = window[:, center_idx].tolist()
            samples.append(sample)
            labels.append(label)

        # Convert to array for DataFrame
        samples = np.array(samples)

        # Create DataFrame
        df = pd.DataFrame({
            'BVP': samples[:, 0],
            'EDA': samples[:, 1],
            'ACC': samples[:, 2],
            'label': labels
        })

        # Save to CSV
        path = f'data/real_{subject_id}_upload.csv'
        df.to_csv(path, index=False)

        # Print statistics
        baseline_count = (df['label'] == 0).sum()
        stress_count = (df['label'] == 1).sum()
        print(f"Saved {len(df)} samples")
        print(f"  Baseline: {baseline_count} ({100*baseline_count/len(df):.1f}%)")
        print(f"  Stress:   {stress_count} ({100*stress_count/len(df):.1f}%)")
        print(f"  Signal ranges:")
        print(f"    BVP: [{df['BVP'].min():.4f}, {df['BVP'].max():.4f}]")
        print(f"    EDA: [{df['EDA'].min():.4f}, {df['EDA'].max():.4f}]")
        print(f"    ACC: [{df['ACC'].min():.4f}, {df['ACC'].max():.4f}]")
        print()

    except Exception as e:
        print(f"Error: {e}\n")

print("Export complete!")
print("\nFiles created (PREPROCESSED - matches training distribution):")
print("  data/real_S2_upload.csv  (training subject)")
print("  data/real_S3_upload.csv  (training subject)")
print("  data/real_S16_upload.csv (TEST SUBJECT - use this)")
print("  data/real_S17_upload.csv (TEST SUBJECT - use this)")
