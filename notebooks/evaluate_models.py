"""
Evaluate and compare original and improved models on test subjects S16, S17.
Run from repo root: python notebooks/evaluate_models.py
"""
import sys
import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.cnn1d import CNN1D
from src.models.maml_model import MAML
from src.data.episode_sampler import sample_episode


def evaluate_cnn(model_path, X_test, y_test, subjects_test, device='cpu'):
    """Evaluate CNN model on test set."""
    model = CNN1D(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    X_test_t = torch.FloatTensor(X_test).to(device)

    with torch.no_grad():
        outputs = model(X_test_t)
        preds = outputs.argmax(dim=1).cpu().numpy()

    return preds


def evaluate_maml_few_shot(model_path, X, y, subjects, test_subjects=[16, 17],
                            n_support=5, device='cpu'):
    """Evaluate MAML on test subjects in few-shot setting."""
    model = CNN1D(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))

    maml = MAML(model, inner_lr=0.01, outer_lr=0.0001, inner_steps=5,
                class_weights=[1.0, 2.5])

    preds, labels = maml.evaluate(
        X, y, subjects,
        test_subjects=test_subjects,
        n_support=n_support,
        device=device
    )

    return np.array(preds), np.array(labels)


def print_detailed_report(model_name, y_true, y_pred):
    """Print detailed classification report."""
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'='*60}")
    print(f"{model_name}")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {acc:.3f}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print(f"\nConfusion Matrix:")
    print(f"  Predicted:     Baseline  Stress")
    print(f"  Actual Baseline    {cm[0,0]:3d}    {cm[0,1]:3d}")
    print(f"  Actual Stress      {cm[1,0]:3d}    {cm[1,1]:3d}")

    # Per-class metrics
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

    baseline_precision = tn / (tn + fn) if (tn + fn) > 0 else 0
    baseline_recall = tn / (tn + fp) if (tn + fp) > 0 else 0
    baseline_f1 = 2 * (baseline_precision * baseline_recall) / (baseline_precision + baseline_recall) if (baseline_precision + baseline_recall) > 0 else 0

    stress_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    stress_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    stress_f1 = 2 * (stress_precision * stress_recall) / (stress_precision + stress_recall) if (stress_precision + stress_recall) > 0 else 0

    print(f"\nBaseline Metrics:")
    print(f"  Precision: {baseline_precision:.3f}")
    print(f"  Recall:    {baseline_recall:.3f}")
    print(f"  F1:        {baseline_f1:.3f}")

    print(f"\nStress Metrics (CRITICAL):")
    print(f"  Precision: {stress_precision:.3f}")
    print(f"  Recall:    {stress_recall:.3f} <- Most important!")
    print(f"  F1:        {stress_f1:.3f}")

    print(f"\nClassification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=['Baseline', 'Stress'],
        zero_division=0
    ))

    return {
        'accuracy': acc,
        'stress_recall': stress_recall,
        'stress_f1': stress_f1,
        'stress_precision': stress_precision,
        'baseline_recall': baseline_recall,
        'baseline_f1': baseline_f1,
        'baseline_precision': baseline_precision,
        'confusion_matrix': cm
    }


def main():
    device = 'cpu'
    print("Loading data...")

    # Load original data (not balanced) for CNN test
    X = np.load('data/processed/X.npy')
    y = np.load('data/processed/y.npy')
    subjects = np.load('data/processed/subjects.npy')

    # Get test subjects
    test_mask = np.isin(subjects, [16, 17])
    X_test = X[test_mask]
    y_test = y[test_mask]

    print(f"Test set: {len(X_test)} windows")
    print(f"  Baseline: {(y_test == 0).sum()}")
    print(f"  Stress: {(y_test == 1).sum()}")

    results = {}

    # Evaluate original MAML
    print("\nEvaluating original MAML (few-shot with S16, S17)...")
    try:
        preds_maml_orig, labels_maml_orig = evaluate_maml_few_shot(
            'results/models/maml_model.pth', X, y, subjects,
            test_subjects=[16, 17], n_support=5, device=device
        )
        results['maml_orig'] = print_detailed_report(
            'ORIGINAL MAML (Few-Shot Adaptation)',
            labels_maml_orig, preds_maml_orig
        )
    except FileNotFoundError:
        print("Original MAML model not found, skipping.")

    # Evaluate improved MAML
    print("\nEvaluating improved MAML (few-shot with S16, S17)...")
    try:
        preds_maml_improved, labels_maml_improved = evaluate_maml_few_shot(
            'results/models/maml_improved.pth', X, y, subjects,
            test_subjects=[16, 17], n_support=5, device=device
        )
        results['maml_improved'] = print_detailed_report(
            'IMPROVED MAML (Weighted Loss + Balanced Data)',
            labels_maml_improved, preds_maml_improved
        )
    except FileNotFoundError:
        print("Improved MAML model not found, skipping.")

    # Summary comparison
    print("\n" + "="*60)
    print("SUMMARY: Stress Recall Comparison")
    print("="*60)
    if 'maml_orig' in results:
        print(f"Original MAML:  {results['maml_orig']['stress_recall']:.3f}")
    if 'maml_improved' in results:
        print(f"Improved MAML:  {results['maml_improved']['stress_recall']:.3f}")
        if 'maml_orig' in results:
            improvement = results['maml_improved']['stress_recall'] - results['maml_orig']['stress_recall']
            print(f"Improvement:   +{improvement:.3f} ({100*improvement/results['maml_orig']['stress_recall']:.1f}%)")


if __name__ == '__main__':
    main()
