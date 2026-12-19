import numpy as np

def confusion_matrix_norm(y_true: list, y_pred: list, num_classes: int | None = None, normalize: str = "none") -> np.ndarray:
    """
    Returns the confusion matrix as a NumPy array.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    if num_classes is None:
        num_classes = int(max(y_true_arr.max(initial=-1), y_pred_arr.max(initial=-1)) + 1)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true_arr, y_pred_arr), 1)

    if normalize == "none":
        return cm

    cm_float = cm.astype(np.float64)
    if normalize == "true":
        row_sums = cm_float.sum(axis=1, keepdims=True)
        return np.divide(cm_float, row_sums, out=np.zeros_like(cm_float), where=row_sums != 0)
    if normalize == "pred":
        col_sums = cm_float.sum(axis=0, keepdims=True)
        return np.divide(cm_float, col_sums, out=np.zeros_like(cm_float), where=col_sums != 0)
    if normalize == "all":
        total = cm_float.sum()
        return cm_float / total if total != 0 else cm_float

    raise ValueError(f"Invalid normalize mode: {normalize!r}")