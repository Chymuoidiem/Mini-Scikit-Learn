"""TV2 · B03, B04. Dataset, DataSplit và train_test_split giữ đúng từng cặp X, y."""

from dataclasses import dataclass
from typing import Self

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
