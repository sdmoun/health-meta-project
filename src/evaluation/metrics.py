import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate(y_true, y_pred):
    """
    Compute all evaluation metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred,
                   average='weighted', zero_division=0)
    cm  = confusion_matrix(y_true, y_pred)

    return {
        'accuracy': acc,
        'f1_score': f1,
        'confusion_matrix': cm
    }


def print_report(y_true, y_pred):
    """
    Print full classification report.
    """
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.3f}")
    print(classification_report(
        y_true, y_pred,
        target_names=['Baseline', 'Stress'],
        zero_division=0
    ))