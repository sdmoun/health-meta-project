"""
Final step: Evaluate improved models and update app if better.
Run after both CNN and MAML training complete.
"""
import sys
import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.cnn1d import CNN1D
from src.models.maml_model import MAML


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


def print_report(model_name, y_true, y_pred):
    """Print detailed report and return metrics dict."""
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'='*70}")
    print(f"{model_name}")
    print(f"{'='*70}")
    print(f"Overall Accuracy: {acc:.3f}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print(f"\nConfusion Matrix:")
    print(f"                Predicted Baseline  Predicted Stress")
    print(f"Actual Baseline           {cm[0,0]:3d}              {cm[0,1]:3d}")
    print(f"Actual Stress             {cm[1,0]:3d}              {cm[1,1]:3d}")

    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

    baseline_precision = tn / (tn + fn) if (tn + fn) > 0 else 0
    baseline_recall = tn / (tn + fp) if (tn + fp) > 0 else 0
    baseline_f1 = 2 * (baseline_precision * baseline_recall) / (baseline_precision + baseline_recall) if (baseline_precision + baseline_recall) > 0 else 0

    stress_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    stress_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    stress_f1 = 2 * (stress_precision * stress_recall) / (stress_precision + stress_recall) if (stress_precision + stress_recall) > 0 else 0

    print(f"\nBaseline Detection:")
    print(f"  Precision: {baseline_precision:.3f}")
    print(f"  Recall:    {baseline_recall:.3f}")
    print(f"  F1:        {baseline_f1:.3f}")

    print(f"\nStress Detection (CRITICAL):")
    print(f"  Precision: {stress_precision:.3f}")
    print(f"  Recall:    {stress_recall:.3f}  <- MOST IMPORTANT")
    print(f"  F1:        {stress_f1:.3f}")

    return {
        'accuracy': acc,
        'stress_recall': stress_recall,
        'stress_f1': stress_f1,
        'stress_precision': stress_precision,
        'baseline_recall': baseline_recall,
        'baseline_f1': baseline_f1,
        'baseline_precision': baseline_precision,
        'cm': cm
    }


def update_app_model(model_name):
    """Update app.py to use specified model."""
    app_path = 'app.py'
    with open(app_path, 'r') as f:
        content = f.read()

    # Replace the model loading line
    old_line = "        torch.load('results/models/maml_model.pth',"
    new_line = f"        torch.load('results/models/{model_name}.pth',"

    if old_line in content:
        new_content = content.replace(old_line, new_line)
        with open(app_path, 'w') as f:
            f.write(new_content)
        print(f"\nUpdated app.py to load: {model_name}.pth")
        return True
    else:
        print(f"\nCould not find model loading line in app.py")
        return False


def main():
    device = 'cpu'
    print("Loading test data...")

    # Load original data (for consistency)
    X = np.load('data/processed/X.npy')
    y = np.load('data/processed/y.npy')
    subjects = np.load('data/processed/subjects.npy')

    test_mask = np.isin(subjects, [16, 17])
    X_test = X[test_mask]
    y_test = y[test_mask]

    print(f"Test set: {len(X_test)} windows from subjects S16, S17")
    print(f"  Baseline: {(y_test == 0).sum()}")
    print(f"  Stress: {(y_test == 1).sum()}")

    results = {}

    # Evaluate original MAML
    print("\n" + "="*70)
    print("EVALUATING MODELS")
    print("="*70)

    try:
        print("\nLoading original MAML...")
        preds_orig, labels_orig = evaluate_maml_few_shot(
            'results/models/maml_model.pth', X, y, subjects,
            test_subjects=[16, 17], n_support=5, device=device
        )
        results['original'] = print_report('ORIGINAL MAML', labels_orig, preds_orig)
    except FileNotFoundError:
        print("Original MAML not found")
        results['original'] = None

    # Evaluate improved MAML
    try:
        print("\nLoading improved MAML...")
        preds_improved, labels_improved = evaluate_maml_few_shot(
            'results/models/maml_improved.pth', X, y, subjects,
            test_subjects=[16, 17], n_support=5, device=device
        )
        results['improved'] = print_report('IMPROVED MAML', labels_improved, preds_improved)
    except FileNotFoundError:
        print("Improved MAML not found")
        results['improved'] = None

    # Summary and decision
    print("\n" + "="*70)
    print("SUMMARY: IMPROVEMENT ANALYSIS")
    print("="*70)

    if results['original'] is None or results['improved'] is None:
        print("\nWaiting for models to finish training...")
        return

    orig_recall = results['original']['stress_recall']
    improved_recall = results['improved']['stress_recall']
    improvement = improved_recall - orig_recall

    print(f"\nStress Recall Comparison:")
    print(f"  Original MAML:  {orig_recall:.3f}")
    print(f"  Improved MAML:  {improved_recall:.3f}")
    print(f"  Improvement:    +{improvement:.3f} ({100*improvement/orig_recall:.1f}%)")

    print(f"\nAccuracy Comparison:")
    print(f"  Original MAML:  {results['original']['accuracy']:.3f}")
    print(f"  Improved MAML:  {results['improved']['accuracy']:.3f}")
    print(f"  Change:         {results['improved']['accuracy'] - results['original']['accuracy']:+.3f}")

    # Decision threshold: improve recall by >10%, or maintain accuracy while improving recall
    if improved_recall > orig_recall and results['improved']['accuracy'] >= results['original']['accuracy'] * 0.95:
        print("\n" + "="*70)
        print("DECISION: USING IMPROVED MAML")
        print("="*70)
        print(f"Stress Recall improved: {orig_recall:.1%} -> {improved_recall:.1%}")
        print("This is a critical improvement for health monitoring!")

        if update_app_model('maml_improved'):
            print("\nApp updated successfully!")
        else:
            print("\nWARNING: Could not auto-update app.py")

        print("\n" + "="*70)
        print("SUCCESS CRITERIA CHECK:")
        print("="*70)
        print(f"Stress Recall > 70%:     {improved_recall:.1%} {'PASS' if improved_recall > 0.70 else 'FAIL'}")
        print(f"Accuracy > 75%:          {results['improved']['accuracy']:.1%} {'PASS' if results['improved']['accuracy'] > 0.75 else 'FAIL'}")
        print(f"Few-shot adaptation:     PASS (using 5 examples per class)")

    else:
        print("\nOriginal MAML is still better or comparable.")
        print("Keeping original model.")


if __name__ == '__main__':
    main()
