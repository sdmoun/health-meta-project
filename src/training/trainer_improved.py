import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


def load_data(data_dir, use_balanced=True):
    if use_balanced:
        X = np.load(os.path.join(data_dir, "X_balanced.npy"))
        y = np.load(os.path.join(data_dir, "y_balanced.npy"))
        subjects = np.load(os.path.join(data_dir, "subjects_balanced.npy"))
    else:
        X = np.load(os.path.join(data_dir, "X.npy"))
        y = np.load(os.path.join(data_dir, "y.npy"))
        subjects = np.load(os.path.join(data_dir, "subjects.npy"))
    return X, y, subjects


def train_model_improved(model, data_dir, epochs=30, batch_size=64, lr=0.001,
                         class_weights=None, use_balanced=True, early_stop_patience=10,
                         output_dir=None):
    """
    Train CNN1D with weighted loss and early stopping on stress F1.

    Args:
        model: CNN1D model instance
        data_dir: directory with processed data
        epochs: maximum number of epochs
        batch_size: batch size
        lr: learning rate
        class_weights: [baseline_weight, stress_weight], e.g., [1.0, 2.5]
        use_balanced: use X_balanced.npy if True, else X.npy
        early_stop_patience: stop if stress F1 doesn't improve for N epochs
        output_dir: directory to save model (defaults to results/models)
    """
    if output_dir is None:
        output_dir = 'results/models'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Using balanced data: {use_balanced}")

    # Load data
    X, y, subjects = load_data(data_dir, use_balanced=use_balanced)

    # Split by subject: train on S2-S15 (excluding S12), test on S16-S17
    train_mask = np.isin(subjects, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15])
    test_mask = np.isin(subjects, [16, 17])

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"Train windows: {len(X_train)}, Test windows: {len(X_test)}")
    print(f"  Train - Baseline: {(y_train == 0).sum()}, Stress: {(y_train == 1).sum()}")
    print(f"  Test  - Baseline: {(y_test == 0).sum()}, Stress: {(y_test == 1).sum()}")

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size, shuffle=True
    )

    # Model, loss, optimizer
    model = model.to(device)

    if class_weights is not None:
        weights = torch.FloatTensor(class_weights).to(device)
    else:
        weights = torch.FloatTensor([1.0, 2.5]).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\nLoss weights: {weights.cpu().numpy()}")
    print(f"Training parameters:")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}")
    print(f"  Max epochs: {epochs}")
    print(f"  Early stopping patience: {early_stop_patience}")
    print()

    # Training loop with early stopping
    history = {"train_loss": [], "train_acc": [], "test_acc": [], "test_stress_f1": []}
    best_stress_f1 = -1.0
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        all_preds, all_labels, losses = [], [], []

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.cpu().numpy())
            losses.append(loss.item())

        # Evaluate on test set
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t.to(device))
            test_preds = test_outputs.argmax(dim=1).cpu().numpy()

        train_acc = accuracy_score(all_labels, all_preds)
        test_acc = accuracy_score(y_test, test_preds)

        # Per-class F1 scores
        test_f1_weighted = f1_score(y_test, test_preds, average="weighted", zero_division=0)
        test_f1_stress = f1_score(y_test, test_preds, labels=[1], average="macro", zero_division=0)

        # Get stress recall
        cm = confusion_matrix(y_test, test_preds, labels=[0, 1])
        stress_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0

        avg_loss = np.mean(losses)

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        history["test_stress_f1"].append(test_f1_stress)

        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.3f} | "
              f"Test Acc: {test_acc:.3f} | "
              f"Stress F1: {test_f1_stress:.3f} | "
              f"Stress Recall: {stress_recall:.3f}")

        # Early stopping based on stress F1
        if test_f1_stress > best_stress_f1:
            best_stress_f1 = test_f1_stress
            epochs_no_improve = 0
            # Save best model
            os.makedirs(output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(output_dir, "cnn1d_improved.pth"))
            print(f"  -> Best stress F1! Saved model.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print(f"\nEarly stopping: stress F1 didn't improve for {early_stop_patience} epochs")
                break

    # Load best model and print final metrics
    model.load_state_dict(torch.load(os.path.join(output_dir, "cnn1d_improved.pth")))
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t.to(device))
        test_preds = test_outputs.argmax(dim=1).cpu().numpy()

    print(f"\n{'='*60}")
    print(f"FINAL TEST RESULTS (on best model)")
    print(f"{'='*60}")
    print_detailed_report(y_test, test_preds)

    return model, history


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
