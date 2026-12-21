"""TV3 · C02. mean_squared_error cho hai vectơ cùng kích thước, độc lập với base.py."""

import numpy as np

from minisk.types import Array


def mean_squared_error(y_true: Array, y_pred: Array) -> float:
    """Trả về trung bình bình phương sai số giữa y_true và y_pred."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true và y_pred phải cùng shape, {y_true.shape} != {y_pred.shape}")
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            f"y_true và y_pred phải là vectơ 1D, nhưng có {y_true.ndim}D và {y_pred.ndim}D"
        )
    if y_true.size == 0:
        raise ValueError("y_true và y_pred không thể rỗng")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("y_true và y_pred không thể chứa các giá trị không hữu hạn")
    return float(np.mean((y_true - y_pred) ** 2))
