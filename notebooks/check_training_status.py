"""
Check the status of model training and readiness for evaluation.
Run anytime: python notebooks/check_training_status.py
"""
import os
from pathlib import Path

print("\n" + "="*70)
print("MODEL TRAINING STATUS CHECK")
print("="*70)

models_dir = Path('results/models')
required_files = {
    'cnn1d_improved.pth': 'Improved CNN (with balanced data + weighted loss)',
    'maml_improved.pth': 'Improved MAML (few-shot with improved CNN)',
    'maml_model.pth': 'Original MAML (for comparison)',
    'cnn1d_baseline.pth': 'Original CNN baseline'
}

print("\nModel Files:")
for model_file, description in required_files.items():
    path = models_dir / model_file
    if path.exists():
        size_kb = path.stat().st_size / 1024
        print(f"  [OK] {model_file:<25} ({size_kb:>6.0f} KB) - {description}")
    else:
        print(f"  [..] {model_file:<25} (missing)    - {description}")

data_dir = Path('data/processed')
print("\nData Files:")
data_files = {
    'X_balanced.npy': 'Augmented stress windows (14090, 3, 320)',
    'y_balanced.npy': 'Balanced labels',
    'subjects_balanced.npy': 'Subject IDs for balanced data',
    'X.npy': 'Original windows (for evaluation)',
    'y.npy': 'Original labels',
    'subjects.npy': 'Subject IDs (original)'
}

for data_file, description in data_files.items():
    path = data_dir / data_file
    if path.exists():
        size_mb = path.stat().st_size / (1024*1024)
        print(f"  [OK] {data_file:<25} ({size_mb:>6.1f} MB) - {description}")
    else:
        print(f"  [..] {data_file:<25} (missing)   - {description}")

print("\nTraining Scripts:")
scripts = {
    'notebooks/train_cnn_improved.py': 'Improved CNN training',
    'notebooks/train_maml_improved.py': 'Improved MAML training',
    'notebooks/evaluate_models.py': 'Model evaluation & comparison',
    'notebooks/finalize_improvements.py': 'Finalization & app update'
}

for script, description in scripts.items():
    if Path(script).exists():
        print(f"  [OK] {script:<40} - {description}")
    else:
        print(f"  [..] {script:<40} - {description}")

print("\n" + "="*70)
print("NEXT STEPS:")
print("="*70)

# Check what's ready
has_cnn_improved = (models_dir / 'cnn1d_improved.pth').exists()
has_maml_improved = (models_dir / 'maml_improved.pth').exists()
has_balanced_data = (data_dir / 'X_balanced.npy').exists()

if not has_balanced_data:
    print("\n1. Generate balanced data:")
    print("   python notebooks/augment_data.py")
elif not has_cnn_improved:
    print("\n1. Train improved CNN:")
    print("   python notebooks/train_cnn_improved.py")
elif not has_maml_improved:
    print("\n1. Train improved MAML (currently running):")
    print("   python notebooks/train_maml_improved.py")
else:
    print("\n1. All models trained! Run evaluation:")
    print("   python notebooks/evaluate_models.py")
    print("\n2. Then auto-finalize and update app:")
    print("   python notebooks/finalize_improvements.py")

print("\n" + "="*70)
