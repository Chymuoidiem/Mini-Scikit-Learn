"""TV3 · C04, C05. LinearRegression với fit, predict và fit_intercept."""

from typing import Self

import numpy as np

from minisk.base import Regressor
from minisk.types import Array
from minisk.validation import check_X, check_X_y


class LinearRegression(Regressor):
    """Hồi quy tuyến tính y = X @ coef_ + intercept_, giải bằng bình phương tối thiểu."""

    # Chỉ có giá trị sau khi gọi fit
    coef_: Array
    intercept_: float
    n_features_in_: int

    def __init__(self, fit_intercept: bool = True) -> None:
        super().__init__(fit_intercept=fit_intercept)
        self._validate_param("fit_intercept", fit_intercept)

    @property
    def fit_intercept(self) -> bool:
        """Cho biết mô hình có học hệ số chặn hay không."""
        return bool(self._params["fit_intercept"])

    def _validate_param(self, key: str, value: object) -> None:
        """Chỉ cho phép fit_intercept nhận giá trị bool."""
        if key == "fit_intercept" and not isinstance(value, bool):
            raise ValueError(f"fit_intercept phải là bool, nhận {type(value).__name__}")

    def fit(self, X: Array, y: Array) -> Self:
        """Học coef_ và intercept_ từ X, y rồi trả về self."""
        X, y = check_X_y(X, y)
        if self.fit_intercept:
            # Trừ trung bình để hệ số chặn không lẫn vào các cột của X
            X_mean = X.mean(axis=0)
            y_mean = float(y.mean())
            self.coef_ = np.linalg.lstsq(X - X_mean, y - y_mean, rcond=None)[0]
            self.intercept_ = y_mean - float(X_mean @ self.coef_)
        else:
            self.coef_ = np.linalg.lstsq(X, y, rcond=None)[0]
            self.intercept_ = 0.0
        self.n_features_in_ = X.shape[1]
        self._is_fitted = True
        return self

    def predict(self, X: Array) -> Array:
        """Dự đoán một giá trị cho mỗi hàng của X."""
        if not self._is_fitted:
            raise RuntimeError("Cần gọi fit() trước khi dự đoán và sau mỗi lần đổi tham số")
        X = check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X có {X.shape[1]} cột, mô hình đã học với {self.n_features_in_} cột")
        y_pred: Array = X @ self.coef_ + self.intercept_
        return y_pred
