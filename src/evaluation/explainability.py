import numpy as np
import torch
import shap
import matplotlib.pyplot as plt


def compute_shap(model, X_background, X_explain):
    """
    Compute SHAP values for signal importance.
    
    Input:
        model       : trained CNN1D model
        X_background: background samples (numpy array)
        X_explain   : samples to explain (numpy array)
    
    Output:
        shap_values : array of shape (N, 3, 320, 2)
    """
    model.eval()
    background = torch.FloatTensor(X_background)
    explainer  = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(
        torch.FloatTensor(X_explain)
    )
    return shap_values


def signal_importance(shap_values, class_idx=1):
    """
    Compute mean absolute SHAP value per signal channel.
    
    Returns importance scores for [BVP, EDA, ACC]
    """
    shap_array = np.array(shap_values)
    importance = np.abs(
        shap_array[:, :, :, class_idx]
    ).mean(axis=(0, 2))
    return importance


def plot_importance(importance, save_path=None):
    """
    Plot signal importance bar chart.
    """
    signals = ['BVP', 'EDA', 'ACC']
    colors  = ['red', 'blue', 'green']

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(signals, importance,
                  color=colors, alpha=0.7)
    ax.set_title('Signal Importance for Stress Detection')
    ax.set_ylabel('Mean |SHAP Value|')

    for bar, val in zip(bars, importance):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.0001,
            f'{val:.5f}', ha='center'
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    plt.close()

    print(f"Most important: {signals[importance.argmax()]}")
    print(f"Least important: {signals[importance.argmin()]}")