"""TV1 · A02. Kiểm tra lớp trừu tượng và Protocol dự đoán."""

from typing import Self

import numpy as np
import pytest

from minisk.base import Estimator, Predictor, Regressor, Transformer
from minisk.types import Array


class FakeRegressor(Regressor):
    """Mô hình hồi quy giả trả về một giá trị 0 cho mỗi mẫu."""

    def fit(self, X: Array, y: Array) -> Self:
        return self

    def predict(self, X: Array) -> Array:
        return np.zeros(X.shape[0], dtype=np.float64)


class FakeTransformer(Transformer):
    """Bộ biến đổi giả trả về bản sao của ma trận đầu vào."""

    def fit(self, X: Array) -> Self:
        return self

    def transform(self, X: Array) -> Array:
        return X.copy()


class FakePredictor:
    """Mô hình giả đáp ứng giao diện Predictor qua chữ ký phương thức."""

    def fit(self, X: Array, y: Array) -> Self:
        return self

    def predict(self, X: Array) -> Array:
        return np.zeros(X.shape[0], dtype=np.float64)


def test_estimator_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        Estimator()  # type: ignore[abstract]


def test_regressor_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        Regressor()  # type: ignore[abstract]


def test_transformer_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        Transformer()  # type: ignore[abstract]


def test_regressor_subclass_can_fit_and_predict(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    model = FakeRegressor()

    assert model.fit(X, y) is model
    assert model.predict(X).shape == y.shape


def test_transformer_subclass_can_fit_and_transform(
    regression_data: tuple[Array, Array],
) -> None:
    X, _ = regression_data
    transformer = FakeTransformer()

    assert transformer.fit(X) is transformer
    np.testing.assert_array_equal(transformer.transform(X), X)


def test_predictor_accepts_class_with_matching_methods(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    model: Predictor = FakePredictor()

    assert model.fit(X=X, y=y) is model
    np.testing.assert_array_equal(model.predict(X=X), np.zeros_like(y))
