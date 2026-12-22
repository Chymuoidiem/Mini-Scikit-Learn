"""TV2 · B02. check_X và check_X_y kiểm tra chiều, số mẫu và giá trị hữu hạn."""

import numpy as np
from numpy.typing import ArrayLike

from minisk.types import Array


def _to_float_array(values: ArrayLike, name: str) -> Array:
    raw = np.asarray(values)
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} phải chứa dữ liệu số, không nhận kiểu bool")
    if raw.dtype.kind == "c":
        raise ValueError(f"{name} phải chứa số thực, không nhận số phức")
    try:
        arr: Array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Không thể chuyển {name} sang mảng float64") from exc
    return arr


def check_X(X: ArrayLike) -> Array:
    """Kiểm tra X là ma trận 2D khác rỗng và chỉ chứa giá trị hữu hạn."""
    arr = _to_float_array(X, "X")
    if arr.ndim != 2:
        raise ValueError(
            f"X phải là mảng 2D dạng (n_samples, n_features), nhận được {arr.shape}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"X không được rỗng, cần ít nhất 1 mẫu và 1 cột, nhận được {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("X không được chứa NaN hoặc vô cực")
    return arr


def check_X_y(X: ArrayLike, y: ArrayLike) -> tuple[Array, Array]:
    """Kiểm tra cặp X (2D) và y (1D) khớp số mẫu và chỉ chứa giá trị hữu hạn."""
    X_arr = check_X(X)
    y_arr = _to_float_array(y, "y")
    if y_arr.ndim != 1:
        raise ValueError(
            f"y phải là vectơ 1D dạng ({X_arr.shape[0]},), nhận được {y_arr.shape}"
        )
    if y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(
            f"Số mẫu của X và y không khớp: {X_arr.shape[0]} != {y_arr.shape[0]}, "
            f"mong đợi y có dạng ({X_arr.shape[0]},)"
        )
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y không được chứa NaN hoặc vô cực")
    return X_arr, y_arr
