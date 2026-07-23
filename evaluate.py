"""
Evaluation utilities:
  - Compute all required metrics (Accuracy, F1, Precision, Recall, AUC, DR, FAR)
  - Statistical tests (paired t-test, ANOVA, confidence intervals, effect size)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix
)
from scipy import stats


def compute_metrics_sklearn(y_true, y_pred, y_prob):
    """
    Compute all metrics for binary classification.
    y_prob should be (N, 2) probability array.
    """
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # AUC: use probability of positive class (class 1)
    if y_prob is not None and y_prob.ndim == 2 and y_prob.shape[1] >= 2:
        try:
            auc = roc_auc_score(y_true, y_prob[:, 1])
        except Exception:
            auc = 0.0
    else:
        auc = 0.0

    # Detection Rate (Recall of attack class = class 1)
    # FAR = False Alarm Rate = FP / (FP + TN)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    else:
        detection_rate = recall  # fallback
        false_alarm_rate = 1 - recall  # rough fallback

    return {
        "Accuracy": float(acc),
        "F1-Macro": float(f1_macro),
        "F1-Micro": float(f1_micro),
        "Precision": float(precision),
        "Recall": float(recall),
        "AUC": float(auc),
        "DetectionRate": float(detection_rate),
        "FalseAlarmRate": float(false_alarm_rate),
    }


def evaluate_model(model, loader, adj=None, model_name=""):
    """Convenience wrapper (mostly for future extensibility)."""
    import torch
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(next(model.parameters()).device)
            if model_name in ["AFS-GN", "GCN"]:
                logits = model(xb, adj.to(xb.device) if adj is not None else None)
            else:
                logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(yb.numpy())
            all_probs.append(probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    return compute_metrics_sklearn(all_labels, all_preds, all_probs)


# ------------------------------------------------------------------
# Statistical tests
# ------------------------------------------------------------------

def paired_ttest(values_a, values_b):
    """Paired t-test between two arrays of metric values across seeds."""
    values_a = np.array(values_a)
    values_b = np.array(values_b)
    if len(values_a) < 2:
        return {"t_stat": 0.0, "df": 0, "p_value": 1.0, "significant": False}
    t_stat, p_value = stats.ttest_rel(values_a, values_b)
    df = len(values_a) - 1
    return {
        "t_stat": float(t_stat),
        "df": int(df),
        "p_value": float(p_value),
        "significant": bool(p_value < 0.05),
    }


def confidence_interval(values, confidence=0.95):
    """Compute mean and CI for a list of values."""
    arr = np.array(values, dtype=float)
    mean = float(np.mean(arr))
    sem = stats.sem(arr)
    if len(arr) > 1 and sem > 0:
        margin = stats.t.ppf((1 + confidence) / 2.0, len(arr) - 1) * sem
    else:
        margin = 0.0
    return {
        "mean": mean,
        "ci_lower": mean - margin,
        "ci_upper": mean + margin,
        "std": float(np.std(arr, ddof=1)),
    }


def cohens_d(values_a, values_b):
    """Compute Cohen's d effect size."""
    a = np.array(values_a, dtype=float)
    b = np.array(values_b, dtype=float)
    pooled_std = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    if pooled_std == 0:
        return 0.0
    d = (np.mean(a) - np.mean(b)) / pooled_std
    return float(d)


def elasticity(best_value, worst_value, param_range):
    """
    Compute elasticity: (relative change in metric) / (relative change in parameter).
    For discrete params, use max range as proxy.
    """
    if worst_value == 0 or param_range == 0:
        return 0.0
    rel_metric = (best_value - worst_value) / abs(worst_value)
    rel_param = 1.0  # normalized per unit change
    return float(rel_metric / rel_param)


def summarize_multi_seed(results_dict, metric="Accuracy"):
    """
    results_dict: {model_name: [metrics_seed1, metrics_seed2, ...]}
    Returns summary table with mean, std, CI per model.
    """
    summary = {}
    for model_name, run_list in results_dict.items():
        values = [r[metric] for r in run_list]
        summary[model_name] = confidence_interval(values)
    return summary
