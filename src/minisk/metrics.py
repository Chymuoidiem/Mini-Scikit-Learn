"""TV3 · C02, C13, C14. Các hàm chấm điểm hồi quy, phân loại và phân cụm."""

import numpy as np
from numpy.typing import ArrayLike

from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import _reject_bool_or_complex, check_X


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


def _scale_to_unit(values: Array) -> tuple[Array, int]:
    """Chia values cho 2**exponent để mọi phần tử nằm trong khoảng -1 đến 1.

    Chia cho lũy thừa của 2 chỉ đổi số mũ của float64 nên không làm tròn các chữ số.
    """
    exponent = int(np.frexp(np.abs(values).max())[1])
    return np.ldexp(values, -exponent), exponent


def mean_squared_error(y_true: Array, y_pred: Array) -> float:
    """Trả về trung bình bình phương sai số giữa y_true và y_pred."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    # Thu nhỏ trước khi bình phương, nếu không tổng có thể tràn số dù trung bình thì không
    errors, exponent = _scale_to_unit(y_true - y_pred)
    mse = float(np.ldexp(np.mean(errors**2), 2 * exponent))
    if not np.isfinite(mse):
        raise InvalidDataError("MSE vượt giới hạn của float64, cần thu nhỏ y trước")
    return mse


def neg_mse(y_true: Array, y_pred: Array) -> float:
    """Trả về số đối của MSE, để điểm càng lớn càng tốt như các chỉ số khác."""
    return -mean_squared_error(y_true, y_pred)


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


def silhouette_score(X: Array, labels: Array) -> float:
    """Trả về trung bình s = (b - a) / max(a, b) của mọi điểm, từ -1 đến 1.

    a là khoảng cách Euclid trung bình tới các điểm khác cùng cụm.
    b là khoảng cách trung bình tới cụm khác gần nhất.
    Điểm đứng một mình trong cụm và điểm có max(a, b) = 0 nhận s = 0.
    """
    X = check_X(X)
    labels = _to_float_array(labels, "labels")
    n_samples = X.shape[0]
    if labels.shape != (n_samples,):
        raise InvalidDataError(
            f"labels phải là vectơ 1D dạng ({n_samples},), nhận được {labels.shape}"
        )
    if not np.all(np.isfinite(labels)):
        raise InvalidDataError("labels không thể chứa các giá trị không hữu hạn")

    # Nhân X với một số dương không đổi điểm, nên thu nhỏ X để tổng khoảng cách không tràn số
    X, _ = _scale_to_unit(X)
    # cluster_ids đổi nhãn bất kỳ thành 0, 1, 2, ... để dùng làm chỉ số mảng
    clusters, cluster_ids, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    if not 2 <= len(clusters) < n_samples:
        raise InvalidDataError(
            f"Số cụm phải từ 2 đến {n_samples - 1} với {n_samples} mẫu, nhận {len(clusters)}"
        )

    scores = np.zeros(n_samples)
    for i, own in enumerate(cluster_ids):
        if sizes[own] == 1:
            continue
        # norm bình phương hiệu nên hiệu rất nhỏ thành 0, hypot thì không
        distances = np.hypot.reduce(X - X[i], axis=1)
        # Tổng khoảng cách từ điểm i tới từng cụm
        totals = np.bincount(cluster_ids, weights=distances)
        # Khoảng cách tới chính nó bằng 0 nên chỉ cần bớt 1 ở mẫu số
        a = totals[own] / (sizes[own] - 1)
        means = totals / sizes
        means[own] = np.inf
        b = means.min()
        if max(a, b) > 0:
            scores[i] = (b - a) / max(a, b)
    return float(np.mean(scores))
