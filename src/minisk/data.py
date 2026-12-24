"""TV2 · B03, B04. Dataset, DataSplit và train_test_split giữ đúng từng cặp X, y."""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk.types import Array
from minisk.validation import check_X_y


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
