"""Visualization utilities for training and evaluation results."""

import numpy as np
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
try:
    import seaborn as sns
except ImportError:
    sns = None
from typing import Dict, List, Optional


def plot_roc_curve(metrics: Dict, save_path: Optional[str] = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 6))

    if 'fpr' in metrics and 'tpr' in metrics:
        ax.plot(metrics['fpr'], metrics['tpr'], color='#F5A623', lw=2,
                label=f"AUC = {metrics.get('auc', 0):.3f}")
    ax.plot([0, 1], [0, 1], 'navy', lw=1.5, ls='--', alpha=0.7)
    ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('1 - Specificity'); ax.set_ylabel('Sensitivity')
    ax.set_title('ROC Curve — TED Detection')
    ax.legend(loc='lower right'); ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_training_history(history: Dict, save_path: Optional[str] = None,
                          fold_idx: int = 0) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val')
    axes[0].set_title(f'Fold {fold_idx+1} — Loss')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history['val_metric'], 'g-', label='AUC')
    axes[1].set_title(f'Fold {fold_idx+1} — AUC')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_confusion_matrix_multi(
    cm: np.ndarray, class_names: list, save_path: Optional[str] = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
