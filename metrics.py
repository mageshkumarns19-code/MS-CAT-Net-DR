# =============================================================
#  MS-CAT-Net — Evaluation Metrics
#  5 Traditional + 4 Novel metrics
# =============================================================

import numpy as np
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score,
    roc_auc_score, cohen_kappa_score
)
from sklearn.preprocessing import label_binarize

NUM_CLASSES = 5


def compute_specificity(y_true, y_pred):
    specs = []
    for c in range(NUM_CLASSES):
        tn = np.sum((y_true != c) & (y_pred != c))
        fp = np.sum((y_true != c) & (y_pred == c))
        specs.append(tn / (tn + fp + 1e-8))
    return float(np.mean(specs))


def quadratic_weighted_kappa(y_true, y_pred):
    """Standard DR grading metric — penalises severity-distant errors."""
    return cohen_kappa_score(y_true, y_pred, weights='quadratic')


def lesion_aware_f1(y_true, y_pred, class_weights):
    """
    Novel metric: F1 weighted by inverse class frequency.
    Penalises models that ignore rare severe classes.
    """
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    w = np.array([class_weights[i] for i in range(len(per_class_f1))])
    w = w / w.sum()
    return float(np.sum(per_class_f1 * w))


def cross_task_consistency(cls_preds, det_preds):
    """
    Novel metric: agreement between classification and detection heads.
    Score = fraction of samples where cls (DR/no-DR) agrees with det head.
    """
    cls_binary = (np.array(cls_preds) > 0).astype(int)
    det_binary  = np.array(det_preds)
    return float(np.mean(cls_binary == det_binary))


def severity_weighted_iou(y_true, y_pred):
    """
    Novel metric: IoU weighted by clinical severity.
    No_DR=0.1, Mild=0.15, Moderate=0.2, Severe=0.25, Proliferate=0.3
    """
    severity_w = np.array([0.1, 0.15, 0.2, 0.25, 0.3])
    ious = []
    for c in range(NUM_CLASSES):
        intersection = np.sum((y_true == c) & (y_pred == c))
        union        = np.sum((y_true == c) | (y_pred == c))
        ious.append(intersection / (union + 1e-8))
    return float(np.sum(np.array(ious) * severity_w))


def compute_all_metrics(y_true, y_pred, y_prob, det_preds, class_weights_dict):
    """
    Compute all 9 metrics.

    Args:
        y_true            : ground truth labels (N,)
        y_pred            : predicted labels (N,)
        y_prob            : predicted probabilities (N, 5)
        det_preds         : detection head predictions (N,) — binary
        class_weights_dict: {0: w0, 1: w1, ...}

    Returns:
        dict with all 9 metric scores
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    cw     = [float(class_weights_dict[i]) for i in range(NUM_CLASSES)]
    y_bin  = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

    # ── 5 Traditional ────────────────────────────────────────
    acc         = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, average='macro', zero_division=0)
    specificity = compute_specificity(y_true, y_pred)
    try:
        auc = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='macro')
    except Exception:
        auc = 0.0
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    # ── 4 Novel ──────────────────────────────────────────────
    qwk    = quadratic_weighted_kappa(y_true, y_pred)
    la_f1  = lesion_aware_f1(y_true, y_pred, cw)
    ctc    = cross_task_consistency(y_pred, det_preds)
    sw_iou = severity_weighted_iou(y_true, y_pred)

    return {
        'Accuracy':               round(acc,         4),
        'Sensitivity':            round(sensitivity,  4),
        'Specificity':            round(specificity,  4),
        'AUC-ROC':                round(auc,          4),
        'F1-macro':               round(f1,           4),
        'QWK':                    round(qwk,          4),
        'Lesion-aware F1':        round(la_f1,        4),
        'Cross-task Consistency': round(ctc,          4),
        'SW-IoU':                 round(sw_iou,       4),
    }
