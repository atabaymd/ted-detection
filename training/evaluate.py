"""
Evaluation module supporting binary and multi-class metrics.

Computes:
  - Per-class sensitivity, specificity
  - Macro/micro AUC-ROC (one-vs-rest for multi-class)
  - Confusion matrix
  - 95% CI for AUC
  - Per-severity-class performance
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report, accuracy_score,
)
from typing import Dict
from scipy.stats import norm


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 3,
    class_names: list = None,
) -> Dict:
    """Compute evaluation metrics for binary or multi-class classification."""

    if class_names is None:
        if num_classes == 2:
            class_names = ["Healthy", "TED"]
        else:
            class_names = ["Healthy", "Mild GO", "Moderate-Severe GO"]

    if num_classes <= 2:
        # For 2-class: convert [N,2] softmax probs to [N] positive-class prob
        if y_prob.ndim == 2:
            y_prob = y_prob[:, 1]
        return _binary_metrics(y_true, y_prob, class_names)
    else:
        return _multiclass_metrics(y_true, y_prob, num_classes, class_names)


def _binary_metrics(y_true, y_prob, class_names) -> Dict:
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true)

    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.0

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    ci_lower, ci_upper = _auc_ci(auc, int(tp + fn), int(tn + fp))

    return {
        'num_classes': 2, 'class_names': class_names,
        'sensitivity': sensitivity, 'specificity': specificity,
        'accuracy': accuracy, 'auc': auc, 'macro_auc': auc,
        'ci_lower': ci_lower, 'ci_upper': ci_upper,
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
        'fpr': fpr, 'tpr': tpr, 'confusion_matrix': confusion_matrix(y_true, y_pred),
    }


def _multiclass_metrics(y_true, y_prob, num_classes, class_names) -> Dict:
    y_pred = y_prob.argmax(axis=1)
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Per-class metrics
    per_class = {}
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        # Per-class AUC (one-vs-rest)
        try:
            binary_true = (y_true == i).astype(int)
            class_auc = roc_auc_score(binary_true, y_prob[:, i])
        except (ValueError, IndexError):
            class_auc = 0.0

        per_class[name] = {
            'sensitivity': round(sens, 4), 'specificity': round(spec, 4),
            'auc': round(class_auc, 4),
            'tp': int(tp), 'fn': int(fn), 'fp': int(fp), 'tn': int(tn),
            'support': int(tp + fn),
        }

    # Macro AUC
    try:
        macro_auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except ValueError:
        macro_auc = np.mean([v['auc'] for v in per_class.values()])

    # TED detection (binary: Healthy vs any GO)
    ted_true = (y_true > 0).astype(int)
    ted_prob = 1.0 - y_prob[:, 0]  # P(any GO) = 1 - P(Healthy)
    ted_pred = (ted_prob >= 0.5).astype(int)

    try:
        ted_auc = roc_auc_score(ted_true, ted_prob)
    except ValueError:
        ted_auc = 0.0

    tn, fp, fn, tp = confusion_matrix(ted_true, ted_pred, labels=[0, 1]).ravel()
    ted_sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ted_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Severity differentiation (among GO cases only)
    go_mask = y_true > 0
    severity_accuracy = 0.0
    if go_mask.sum() > 0:
        go_true = y_true[go_mask]
        go_pred = y_pred[go_mask]
        severity_accuracy = accuracy_score(go_true, go_pred)

    return {
        'num_classes': num_classes, 'class_names': class_names,
        'accuracy': accuracy, 'macro_auc': macro_auc,
        'per_class': per_class, 'confusion_matrix': cm,
        # Binary TED detection metrics
        'ted_detection_auc': ted_auc,
        'ted_detection_sensitivity': ted_sensitivity,
        'ted_detection_specificity': ted_specificity,
        # Severity differentiation
        'severity_accuracy': severity_accuracy,
    }


def _auc_ci(auc, n_pos, n_neg, alpha=0.05):
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    n1, n2 = max(n_pos, 1), max(n_neg, 1)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) +
                  (n2 - 1) * (q2 - auc**2)) / (n1 * n2))
    z = norm.ppf(1 - alpha / 2)
    return max(0, auc - z * se), min(1, auc + z * se)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    num_classes: int = 3,
) -> Dict:
    model.eval()

    # ── Derive device from model weights (most reliable) ──
    # The string 'device' arg can mismatch on macOS MPS background threads.
    try:
        _dev = next(model.parameters()).device
    except StopIteration:
        _dev = torch.device(device)

    all_labels, all_probs = [], []
    total_loss = 0.0
    n_batches = 0

    criterion = nn.CrossEntropyLoss()

    for batch in dataloader:
        left = batch['left_eye'].to(_dev)
        right = batch['pseudo_right_eye'].to(_dev)
        labels = batch['label'].to(_dev)

        probs, logits = model(left, right)

        loss = criterion(logits, labels)

        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        total_loss += loss.item()
        n_batches += 1

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)

    metrics = compute_metrics(y_true, y_prob, num_classes)
    metrics['loss'] = total_loss / max(n_batches, 1)
    metrics['y_true'] = y_true
    metrics['y_prob'] = y_prob

    return metrics


def print_evaluation_report(metrics: Dict, title: str = "Evaluation Results"):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

    if metrics.get('num_classes', 2) <= 2:
        print(f"  AUC:          {metrics['auc']:.4f} "
              f"(95% CI: {metrics.get('ci_lower', 0):.4f}-{metrics.get('ci_upper', 0):.4f})")
        print(f"  Sensitivity:  {metrics['sensitivity']:.4f}")
        print(f"  Specificity:  {metrics['specificity']:.4f}")
        print(f"  Accuracy:     {metrics['accuracy']:.4f}")
    else:
        print(f"  Overall Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Macro AUC:         {metrics['macro_auc']:.4f}")
        print(f"\n  TED Detection (binary):")
        print(f"    AUC:         {metrics['ted_detection_auc']:.4f}")
        print(f"    Sensitivity: {metrics['ted_detection_sensitivity']:.4f}")
        print(f"    Specificity: {metrics['ted_detection_specificity']:.4f}")
        print(f"\n  Severity Accuracy (among GO cases): {metrics['severity_accuracy']:.4f}")
        print(f"\n  Per-class performance:")
        for name, vals in metrics.get('per_class', {}).items():
            print(f"    {name:20s}: Sens={vals['sensitivity']:.3f}  "
                  f"Spec={vals['specificity']:.3f}  AUC={vals['auc']:.3f}  "
                  f"(n={vals['support']})")

    print(f"\n  Confusion Matrix:")
    cm = metrics.get('confusion_matrix', np.zeros((2, 2)))
    names = metrics.get('class_names', [])
    header = "  " + " " * 18 + "  ".join(f"{n[:8]:>8s}" for n in names)
    print(header)
    for i, row in enumerate(cm):
        name = names[i] if i < len(names) else f"Class {i}"
        print(f"  {name:16s}  " + "  ".join(f"{int(v):8d}" for v in row))

    print(f"{'='*60}")
