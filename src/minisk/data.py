"""TV2 · B03, B04, B13. Dataset, DataSplit và train_test_split giữ đúng từng cặp X, y."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import check_X_y


def _has_invalid_contains_value(values: object) -> bool:
    if isinstance(values, (bool, np.bool_, complex, np.complexfloating)):
        return True
    if isinstance(values, (str, bytes, np.str_, np.bytes_)):
        return True
    if isinstance(values, np.ndarray):
        if values.dtype.kind in ("b", "c", "U", "S"):
            return True
        if values.dtype.kind == "O":
            return any(_has_invalid_contains_value(item) for item in values.flat)
        return False
    if isinstance(values, (list, tuple)):
        return any(_has_invalid_contains_value(item) for item in values)
    return False


class Dataset:
    """Tập dữ liệu có giám sát giữ bản sao riêng của X và y."""

    def __init__(self, X: ArrayLike, y: ArrayLike) -> None:
        X_arr, y_arr = check_X_y(X, y)
        self._X: Array = X_arr.copy()
        self._y: Array = y_arr.copy()

    @classmethod
    def from_arrays(cls, X: ArrayLike, y: ArrayLike) -> Self:
        """Khởi tạo Dataset từ cặp mảng X và y."""
        return cls(X, y)

    @property
    def X(self) -> Array:
        """Trả về bản sao ma trận đặc trưng X."""
        return self._X.copy()

    @property
    def y(self) -> Array:
        """Trả về bản sao vectơ đích y."""
        return self._y.copy()

    def __len__(self) -> int:
        return int(self._X.shape[0])

    def __iter__(self) -> Iterator[tuple[Array, float]]:
        """Duyệt từng cặp (bản sao hàng X, nhãn y) bằng generator."""
        for idx in range(len(self)):
            yield self._X[idx].copy(), float(self._y[idx])

    def __contains__(self, row: object) -> bool:
        """Kiểm tra cặp (x, y) có mặt trong tập dữ liệu hay không."""
        if not isinstance(row, tuple) or len(row) != 2:
            return False
        x_raw, y_raw = row
        if _has_invalid_contains_value(x_raw) or _has_invalid_contains_value(y_raw):
            return False
        try:
            x_arr = np.asarray(x_raw)
            y_arr = np.asarray(y_raw)
            if x_arr.dtype.kind in ("b", "c", "U", "S") or y_arr.dtype.kind in (
                "b",
                "c",
                "U",
                "S",
            ):
                return False
            if y_arr.ndim != 0:
                return False
            x_float = np.asarray(x_arr, dtype=np.float64)
            y_float = float(y_arr)
        except (TypeError, ValueError, OverflowError):
            return False
        if x_float.ndim != 1 or x_float.shape[0] != self._X.shape[1]:
            return False
        if not np.all(np.isfinite(x_float)) or not np.isfinite(y_float):
            return False
        return any(
            bool(np.array_equal(self._X[idx], x_float)) and float(self._y[idx]) == y_float
            for idx in range(len(self))
        )

    def __add__(self, other: object) -> Self:
        """Ghép hai Dataset có cùng số cột thành một Dataset mới."""
        if not isinstance(other, Dataset):
            return NotImplemented
        if self._X.shape[1] != other._X.shape[1]:
            raise InvalidDataError(
                f"Không thể ghép Dataset {self._X.shape[1]} cột "
                f"với Dataset {other._X.shape[1]} cột"
            )
        return type(self)(
            np.vstack((self._X, other._X)),
            np.concatenate((self._y, other._y)),
        )

    def __repr__(self) -> str:
        """Hiển thị tóm tắt kích thước tập dữ liệu, không in toàn bộ mẫu."""
        n_samples, n_features = self._X.shape
        return f"{type(self).__name__}(n_samples={n_samples}, n_features={n_features})"


@dataclass(frozen=True)
class DataSplit:
    """Kết quả tách tập dữ liệu gồm hai phần train và test."""

    train: Dataset
    test: Dataset


def train_test_split(
    dataset: Dataset,
    test_size: int | float = 0.25,
    shuffle: bool = False,
    seed: int | None = 42,
) -> DataSplit:
    """Chia Dataset thành hai tập train và test bằng chung một mảng chỉ số."""
    if not isinstance(dataset, Dataset):
        raise TypeError(
            f"dataset phải là thực thể Dataset, nhận được {type(dataset).__name__}"
        )
    if isinstance(test_size, bool):
        raise ValueError("test_size phải là số nguyên hoặc số thực, không nhận kiểu bool")

    n_samples = len(dataset)
    if n_samples < 2:
        raise ValueError(f"dataset cần ít nhất 2 mẫu để chia tập, nhận được {n_samples}")

    if isinstance(test_size, int):
        n_test = test_size
    elif isinstance(test_size, float):
        if not np.isfinite(test_size) or not (0.0 < test_size < 1.0):
            raise ValueError(
                f"test_size kiểu float phải nằm trong khoảng (0, 1), nhận được {test_size}"
            )
        n_test = round(n_samples * test_size)
    else:
        raise ValueError(
            f"test_size phải là int hoặc float, nhận được {type(test_size).__name__}"
        )

    if n_test <= 0 or n_test >= n_samples:
        raise ValueError(
            f"test_size={test_size} tạo ra tập rỗng với n_samples={n_samples}; "
            f"cần 1 <= n_test <= {n_samples - 1}"
        )

    n_train = n_samples - n_test
    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n_samples)
    else:
        indices = np.arange(n_samples, dtype=np.intp)

    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    X_all = dataset.X
    y_all = dataset.y
    return DataSplit(
        train=Dataset.from_arrays(X_all[train_idx], y_all[train_idx]),
        test=Dataset.from_arrays(X_all[test_idx], y_all[test_idx]),
    )
