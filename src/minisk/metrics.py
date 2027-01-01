"""TV3 · C02, C13. MSE, accuracy, precision và recall macro, độc lập với base.py."""

import numpy as np
from numpy.typing import ArrayLike

from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import _reject_bool_or_complex


def _to_float_array(values: ArrayLike, name: str) -> Array:
    """Chuyển đầu vào thành mảng float64, chặn bool, chuỗi và số phức."""
    # np.asarray đổi [True, 2.0] thành [1.0, 2.0] nên phải chặn bool trong danh sách từ trước
    if not isinstance(values, np.ndarray):
        _reject_bool_or_complex(values, name)
    try:
        array = np.asarray(values)
    except ValueError as error:
        raise InvalidDataError(f"{name} không phải mảng số hợp lệ") from error
    # i: số nguyên, u: số nguyên không dấu, f: số thực
    if array.dtype.kind not in "iuf":
        raise InvalidDataError(f"{name} phải chứa số thực, nhận dtype {array.dtype}")
    return array.astype(np.float64)


def _check_pair(y_true: Array, y_pred: Array) -> tuple[Array, Array]:
    """Kiểm tra y_true và y_pred là hai vectơ 1D cùng độ dài, khác rỗng và hữu hạn."""
    y_true = _to_float_array(y_true, "y_true")
    y_pred = _to_float_array(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise InvalidDataError(
            f"y_true và y_pred phải cùng shape, {y_true.shape} != {y_pred.shape}"
        )
    if y_true.ndim != 1:
        raise InvalidDataError(f"y_true và y_pred phải là vectơ 1D, nhưng có {y_true.ndim}D")
    if y_true.size == 0:
        raise InvalidDataError("y_true và y_pred không thể rỗng")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise InvalidDataError("y_true và y_pred không thể chứa các giá trị không hữu hạn")
    return y_true, y_pred


def mean_squared_error(y_true: Array, y_pred: Array) -> float:
    """Trả về trung bình bình phương sai số giữa y_true và y_pred."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def accuracy_score(y_true: Array, y_pred: Array) -> float:
    """Trả về tỷ lệ mẫu được đoán đúng nhãn."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def _macro_average(y_true: Array, y_pred: Array, counted: Array) -> float:
    """Lấy trung bình cộng tỷ lệ đoán đúng của từng lớp, mẫu số đếm trong counted.

    Lớp lấy từ cả nhãn thật lẫn nhãn đoán. Lớp có mẫu số bằng 0 được tính là 0.
    """
    ratios = []
    for label in np.union1d(y_true, y_pred):
        correct = np.count_nonzero((y_true == label) & (y_pred == label))
        total = np.count_nonzero(counted == label)
        ratios.append(correct / total if total else 0.0)
    return float(np.mean(ratios))


def precision_score(y_true: Array, y_pred: Array) -> float:
    """Trả về precision macro: trong các lần đoán một lớp, bao nhiêu phần đúng."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return _macro_average(y_true, y_pred, counted=y_pred)


def recall_score(y_true: Array, y_pred: Array) -> float:
    """Trả về recall macro: trong các mẫu thật của một lớp, bao nhiêu phần được đoán đúng."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return _macro_average(y_true, y_pred, counted=y_true)
