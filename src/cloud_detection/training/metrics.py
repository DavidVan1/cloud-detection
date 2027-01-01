import numpy as np

CLASS_NAMES = ("clear", "thick_cloud", "thin_cloud", "cloud_shadow")


def update_confusion_matrix(
    cm: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 4,
    ignore_index: int = 255,
) -> None:
    """Update confusion matrix cm in-place given true labels y_true and predicted labels y_pred."""
    valid_mask = (y_true != ignore_index) & (y_true >= 0) & (y_true < num_classes)
    valid_y_true = y_true[valid_mask]
    valid_y_pred = y_pred[valid_mask]
    indices = valid_y_true * num_classes + valid_y_pred
    cm += np.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def compute_metrics(conf_matrix: np.ndarray) -> dict:
    """Compute metrics (IoU, precision, recall, F1) from confusion matrix."""
    cm = conf_matrix.astype(np.float64)

    tp = np.diag(cm)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    union = actual + predicted - tp

    iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)

    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.full_like(tp, np.nan), where=denom > 0)

    # Binary cloud mask: {1: thick, 2: thin} vs {0: clear, 3: shadow}
    cloud_idx = [1, 2]
    non_cloud_idx = [0, 3]
    bin_tp = float(cm[np.ix_(cloud_idx, cloud_idx)].sum())
    bin_fp = float(cm[np.ix_(non_cloud_idx, cloud_idx)].sum())
    bin_fn = float(cm[np.ix_(cloud_idx, non_cloud_idx)].sum())
    bin_union = bin_tp + bin_fp + bin_fn
    bin_cloud_iou = float(bin_tp / bin_union) if bin_union > 0 else float("nan")
    bin_cloud_f1 = float((2.0 * bin_tp) / (2.0 * bin_tp + bin_fp + bin_fn)) if (2.0 * bin_tp + bin_fp + bin_fn) > 0 else float("nan")

    print(f1, float(np.nanmean(f1)))
    return {
        "f1_per_class": f1,
        "iou_per_class": iou,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "macro_f1": float(np.nanmean(f1)),
        "mean_iou": float(np.nanmean(iou)),
        "binary_cloud_f1": bin_cloud_f1,
        "binary_cloud_iou": bin_cloud_iou,
    }
