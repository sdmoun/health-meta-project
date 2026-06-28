"""
Train improved MAML with balanced data and weighted loss.
Uses cnn1d_improved.pth as starting point.
Run from repo root: python notebooks/train_maml_improved.py
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from src.models.cnn1d import CNN1D
from src.training.meta_trainer_improved import meta_train_improved

# Create model and load improved CNN weights
model = CNN1D(num_classes=2, dropout=0.5)
model.load_state_dict(torch.load('results/models/cnn1d_improved.pth'))

print("Training improved MAML with:")
print("  - Starting from cnn1d_improved.pth")
print("  - Balanced augmented data")
print("  - Weighted loss [1.0, 2.5]")
print("  - 30 epochs, 50 episodes per epoch")
print("  - inner_lr=0.01, outer_lr=0.0001, inner_steps=5")
print()

# Train
maml, history = meta_train_improved(
    model,
    data_dir='data/processed',
    epochs=30,
    n_episodes=50,
    n_support=5,
    n_query=15,
    inner_lr=0.01,
    outer_lr=0.0001,
    inner_steps=5,
    class_weights=[1.0, 2.5],
    use_balanced=True,
    output_dir='results/models'
)

print("\nImproved MAML training complete!")
print("Model saved to: results/models/maml_improved.pth")
