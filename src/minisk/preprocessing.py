"""TV2 · B05, B12. StandardScaler, MinMaxScaler và LabelEncoder."""

from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from minisk.base import Transformer
from minisk.errors import InvalidDataError
from minisk.mixins import ReprMixin
from minisk.types import Array
from minisk.validation import _to_float_array, check_is_fitted, check_n_features, check_X


class StandardScaler(Transformer):
    """Chuẩn hóa từng cột theo trung bình và độ lệch chuẩn của tập huấn luyện."""

    mean_: Array
    scale_: Array
    n_features_in_: int

    def __init__(self) -> None:
        self._is_fitted = False

    def fit(self, X: ArrayLike) -> Self:
        """Tính mean_ và scale_ (ddof=0) trên X, cột hằng dùng giá trị gốc và hệ số chia 1.0."""
        X_arr = check_X(X)
        is_constant = np.all(X_arr == X_arr[0], axis=0)
        mean: Array = np.where(
            is_constant,
            X_arr[0],
            np.mean(X_arr, axis=0, dtype=np.float64),
        ).astype(np.float64)
        std: Array = np.std(X_arr, axis=0, ddof=0, dtype=np.float64)
        scale: Array = np.where(is_constant | (std == 0.0), 1.0, std).astype(np.float64)

        self.mean_ = mean
        self.scale_ = scale
        self.n_features_in_ = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def transform(self, X: ArrayLike) -> Array:
        """Biến đổi X bằng mean_ và scale_ đã học mà không sửa mảng đầu vào."""
        if not self._is_fitted:
            raise RuntimeError("Cần gọi fit() trước khi gọi transform()")
        X_arr = check_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X có {X_arr.shape[1]} cột, bộ chuẩn hóa đã học với {self.n_features_in_} cột"
            )
        scaled: Array = (X_arr - self.mean_) / self.scale_
        return scaled

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class MinMaxScaler(Transformer):
    """Đưa từng cột về đoạn [0, 1] theo min và khoảng biến thiên của tập huấn luyện."""

    data_min_: Array
    range_: Array
    n_features_in_: int

    def __init__(self) -> None:
        self._is_fitted = False

    def fit(self, X: ArrayLike) -> Self:
        """Tính data_min_ và range_ trên X; cột hằng dùng giá trị gốc và range_ bằng 1.0."""
        X_arr = check_X(X)
        is_constant = np.all(X_arr == X_arr[0], axis=0)
        data_min: Array = np.where(
            is_constant,
            X_arr[0],
            np.min(X_arr, axis=0),
        ).astype(np.float64)
        data_max: Array = np.where(
            is_constant,
            X_arr[0],
            np.max(X_arr, axis=0),
        ).astype(np.float64)
        raw_range: Array = (data_max - data_min).astype(np.float64)
        feature_range: Array = np.where(
            is_constant | (raw_range == 0.0),
            1.0,
            raw_range,
        ).astype(np.float64)

        self.data_min_ = data_min
        self.range_ = feature_range
        self.n_features_in_ = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def transform(self, X: ArrayLike) -> Array:
        """Biến đổi X theo data_min_ và range_ đã học, không cắt giá trị và không sửa X."""
        check_is_fitted(self._is_fitted)
        X_arr = check_X(X)
        check_n_features(X_arr, self.n_features_in_)
        scaled: Array = (X_arr - self.data_min_) / self.range_
        return scaled


def _validate_raw_code_values(values: object) -> None:
    if isinstance(values, (str, bytes, np.str_, np.bytes_)):
        raise InvalidDataError("codes phải chứa mã số nguyên, không nhận chuỗi")
    if isinstance(values, (bool, np.bool_, complex, np.complexfloating)):
        return
    if isinstance(values, (int, np.integer)):
        return
    if isinstance(values, (float, np.floating)):
        if not np.isfinite(values):
            raise InvalidDataError("codes không được chứa NaN hoặc vô cực")
        if values != np.trunc(values):
            raise InvalidDataError(f"Mã nhãn phải là số nguyên, nhận được {values}")
        return
    if isinstance(values, np.ndarray):
        if values.dtype.kind in ("U", "S"):
            raise InvalidDataError("codes phải chứa mã số nguyên, không nhận chuỗi")
        if values.dtype.kind == "f":
            if not np.all(np.isfinite(values)):
                raise InvalidDataError("codes không được chứa NaN hoặc vô cực")
            if not np.all(values == np.trunc(values)):
                raise InvalidDataError("Mã nhãn phải là số nguyên, không nhận số phân số")
            return
        if values.dtype.kind in ("i", "u", "b", "c"):
            return
        if values.dtype.kind == "O":
            for item in values.flat:
                _validate_raw_code_values(item)
            return
        raise InvalidDataError(
            f"codes chỉ nhận số nguyên hoặc số thực nguyên, nhận được dtype {values.dtype}"
        )
    if isinstance(values, (list, tuple)):
        for item in values:
            _validate_raw_code_values(item)
        return
    raise InvalidDataError(
        f"codes chỉ nhận số nguyên hoặc số thực nguyên, nhận được {type(values).__name__}"
    )


class LabelEncoder(ReprMixin):
    """Mã hóa nhãn chuỗi thành mã số nguyên tăng dần theo thứ tự từ điển."""

    classes_: NDArray[np.str_]

    def __init__(self) -> None:
        self._is_fitted = False

    def _validate_labels(self, labels: Sequence[str]) -> list[str]:
        if isinstance(labels, (str, bytes)):
            raise InvalidDataError("labels phải là dãy nhãn chuỗi, không nhận một chuỗi đơn")
        items = list(labels)
        if not items:
            raise InvalidDataError("labels không được rỗng")
        for idx, item in enumerate(items):
            if not isinstance(item, str):
                raise InvalidDataError(
                    f"Nhãn tại vị trí {idx} phải là str, nhận được {type(item).__name__}"
                )
            if not item.strip():
                raise InvalidDataError(f"Nhãn tại vị trí {idx} không được rỗng")
        return items

    def fit(self, labels: Sequence[str]) -> Self:
        """Học danh sách nhãn duy nhất đã sắp xếp tăng dần."""
        items = self._validate_labels(labels)
        self.classes_ = np.array(sorted(set(items)), dtype=np.str_)
        self._is_fitted = True
        return self

    def transform(self, labels: Sequence[str]) -> Array:
        """Chuyển dãy nhãn chuỗi thành vectơ mã số kiểu float64."""
        check_is_fitted(self._is_fitted)
        items = self._validate_labels(labels)
        mapping = {str(label): idx for idx, label in enumerate(self.classes_)}
        codes: list[int] = []
        for item in items:
            if item not in mapping:
                raise InvalidDataError(f"Nhãn lạ chưa từng thấy khi fit: {item!r}")
            codes.append(mapping[item])
        return np.array(codes, dtype=np.float64)

    def inverse_transform(self, codes: ArrayLike) -> list[str]:
        """Giải mã vectơ mã số nguyên không âm về danh sách nhãn gốc."""
        check_is_fitted(self._is_fitted)
        _validate_raw_code_values(codes)
        arr = _to_float_array(codes, "codes")
        if arr.ndim != 1:
            raise InvalidDataError(f"codes phải là vectơ 1D, nhận được {arr.shape}")
        if arr.size == 0:
            raise InvalidDataError("codes không được rỗng")
        if not np.all(np.isfinite(arr)):
            raise InvalidDataError("codes không được chứa NaN hoặc vô cực")

        n_classes = int(self.classes_.shape[0])
        labels: list[str] = []
        for val in arr:
            num = float(val)
            if not num.is_integer():
                raise InvalidDataError(f"Mã nhãn phải là số nguyên, nhận được {num}")
            idx = int(num)
            if idx < 0 or idx >= n_classes:
                raise InvalidDataError(
                    f"Mã nhãn {idx} nằm ngoài phạm vi hợp lệ [0, {n_classes - 1}]"
                )
            labels.append(str(self.classes_[idx]))
        return labels
