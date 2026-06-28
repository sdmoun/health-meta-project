"""
Train improved CNN1D with balanced data and weighted loss.
Run from repo root: python notebooks/train_cnn_improved.py
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.cnn1d import CNN1D
from src.training.trainer_improved import train_model_improved

# Create model
model = CNN1D(num_classes=2, dropout=0.5)

print("Training improved CNN1D with:")
print("  - Balanced augmented data (7045 baseline, 7045 stress)")
print("  - Weighted loss [1.0, 2.5] to penalize missing stress")
print("  - Early stopping on stress F1")
print("  - Batch size 64, learning rate 0.001")
print()

# Train
model_trained, history = train_model_improved(
    model,
    data_dir='data/processed',
    epochs=30,
    batch_size=64,
    lr=0.001,
    class_weights=[1.0, 2.5],
    use_balanced=True,
    early_stop_patience=10,
    output_dir='results/models'
)

print("\nImproved CNN training complete!")
print("Model saved to: results/models/cnn1d_improved.pth")
