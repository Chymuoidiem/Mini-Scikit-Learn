"""TV2 · B05. StandardScaler học mean_ và scale_ từ tập huấn luyện."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk.base import Transformer
from minisk.types import Array
from minisk.validation import check_X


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
