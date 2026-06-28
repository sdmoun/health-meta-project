import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from src.data.episode_sampler import get_episodes
from src.models.maml_model import MAML


def meta_train_improved(model, data_dir, epochs=30, n_episodes=50,
                        n_support=5, n_query=15,
                        inner_lr=0.01, outer_lr=0.0001, inner_steps=5,
                        class_weights=None, use_balanced=True, output_dir=None):
    """
    Train MAML with weighted loss and balanced data.

    Args:
        model: CNN1D model instance (will be wrapped in MAML)
        data_dir: directory with processed data
        epochs: number of meta-training epochs
        n_episodes: number of episodes per epoch
        n_support: support set size per class
        n_query: query set size per class
        inner_lr: inner loop (task-specific) learning rate
        outer_lr: outer loop (meta) learning rate
        inner_steps: SGD steps in inner loop
        class_weights: [baseline_weight, stress_weight], e.g., [1.0, 2.5]
        use_balanced: use X_balanced.npy if True
        output_dir: directory to save model (defaults to results/models)
    """
    if output_dir is None:
        output_dir = 'results/models'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Using balanced data: {use_balanced}")

    # Load data
    if use_balanced:
        X = np.load(os.path.join(data_dir, "X_balanced.npy"))
        y = np.load(os.path.join(data_dir, "y_balanced.npy"))
        subjects = np.load(os.path.join(data_dir, "subjects_balanced.npy"))
    else:
        X = np.load(os.path.join(data_dir, "X.npy"))
        y = np.load(os.path.join(data_dir, "y.npy"))
        subjects = np.load(os.path.join(data_dir, "subjects.npy"))

    # Subject splits
    train_subjects = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
    test_subjects = [16, 17]

    print(f"Train subjects: {train_subjects}")
    print(f"Test subjects:  {test_subjects}")
    print(f"Episodes per epoch: {n_episodes}")
    print(f"Support set size: {n_support} per class")
    print()

    # Create MAML wrapper with weighted loss
    maml = MAML(model, inner_lr=inner_lr,
                outer_lr=outer_lr, inner_steps=inner_steps,
                class_weights=class_weights)

    print(f"MAML configuration:")
    print(f"  Inner LR: {inner_lr}")
    print(f"  Outer LR: {outer_lr}")
    print(f"  Inner steps: {inner_steps}")
    if class_weights:
        print(f"  Class weights: {class_weights}")
    print()

    history = {"meta_loss": [], "test_acc": [], "test_stress_f1": [], "test_stress_recall": []}

    for epoch in range(epochs):
        # Sample episodes from training subjects
        episodes = get_episodes(
            X, y, subjects,
            subjects=train_subjects,
            n_episodes=n_episodes,
            n_support=n_support,
            n_query=n_query
        )

        # Outer loop update
        avg_loss, train_preds, train_labels = maml.outer_loop(
            episodes, device
        )

        # Evaluate on test subjects
        test_preds, test_labels = maml.evaluate(
            X, y, subjects,
            test_subjects=test_subjects,
            n_support=n_support,
            device=device
        )

        test_acc = accuracy_score(test_labels, test_preds)
        test_f1_weighted = f1_score(test_labels, test_preds,
                                    average="weighted", zero_division=0)
        test_f1_stress = f1_score(test_labels, test_preds,
                                  labels=[1], average="macro", zero_division=0)

        # Get stress recall
        cm = confusion_matrix(test_labels, test_preds, labels=[0, 1])
        stress_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0

        history["meta_loss"].append(avg_loss)
        history["test_acc"].append(test_acc)
        history["test_stress_f1"].append(test_f1_stress)
        history["test_stress_recall"].append(stress_recall)

        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Meta Loss: {avg_loss:.4f} | "
              f"Test Acc: {test_acc:.3f} | "
              f"Stress F1: {test_f1_stress:.3f} | "
              f"Stress Recall: {stress_recall:.3f}")

    # Save model
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(),
               os.path.join(output_dir, "maml_improved.pth"))
    print("\nMAML improved model saved to results/models/maml_improved.pth")

    # Print final evaluation
    print(f"\n{'='*60}")
    print(f"FINAL EVALUATION (MAML Improved)")
    print(f"{'='*60}")
    print_detailed_report(test_labels, test_preds)

    return maml, history


def print_detailed_report(y_true, y_pred):
    """
    Print detailed classification report with per-class metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall Accuracy: {acc:.3f}")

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

    print(f"\nFull Classification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=['Baseline', 'Stress'],
        zero_division=0
    ))
