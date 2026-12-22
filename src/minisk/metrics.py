"""TV3 · C02. mean_squared_error cho hai vectơ cùng kích thước, độc lập với base.py."""

import numpy as np

from minisk.types import Array


def _to_float_array(values: Array, name: str) -> Array:
    """Chuyển đầu vào thành mảng float64, chặn bool, chuỗi và số phức."""
    try:
        array = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{name} không phải mảng số hợp lệ") from error
    # i: số nguyên, u: số nguyên không dấu, f: số thực
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} phải chứa số thực, nhận dtype {array.dtype}")
    return array.astype(np.float64)


def mean_squared_error(y_true: Array, y_pred: Array) -> float:
    """Trả về trung bình bình phương sai số giữa y_true và y_pred."""
    y_true = _to_float_array(y_true, "y_true")
    y_pred = _to_float_array(y_pred, "y_pred")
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
