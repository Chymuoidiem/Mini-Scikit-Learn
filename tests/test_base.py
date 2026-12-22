"""TV1 · A02, A03. Kiểm tra giao diện, tham số và trạng thái mô hình."""

from typing import Self

import numpy as np
import pytest

from minisk.base import Estimator, Predictor, Regressor, Transformer
from minisk.types import Array


class FakeRegressor(Regressor):
    """Mô hình hồi quy giả trả về một giá trị 0 cho mỗi mẫu."""

    def fit(self, X: Array, y: Array) -> Self:
        self._is_fitted = True
        return self

    def predict(self, X: Array) -> Array:
        if not self._is_fitted:
            raise RuntimeError("Cần gọi fit() trước khi dự đoán.")
        return np.zeros(X.shape[0], dtype=np.float64)

    def _validate_param(self, key: str, value: object) -> None:
        if key == "fit_intercept" and not isinstance(value, bool):
            raise ValueError("fit_intercept phải có kiểu bool")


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


def test_get_params_returns_a_copy() -> None:
    model = FakeRegressor(fit_intercept=True)
    params = model.get_params()
    params["fit_intercept"] = False

    assert model.get_params() == {"fit_intercept": True}


def test_set_params_rejects_unknown_keys_without_updating() -> None:
    model = FakeRegressor(fit_intercept=True)

    with pytest.raises(ValueError, match="unknown"):
        model.set_params(fit_intercept=False, unknown=True)

    assert model.get_params() == {"fit_intercept": True}


def test_set_params_requires_refit_when_value_changes(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    model = FakeRegressor(fit_intercept=True)

    model.fit(X, y)
    assert model.predict(X).shape == y.shape

    assert model.set_params(fit_intercept=False) is model
    assert model.get_params()["fit_intercept"] is False
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(X)

    model.fit(X, y)
    assert model.predict(X).shape == y.shape


def test_set_params_keeps_fit_when_value_is_unchanged(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    model = FakeRegressor(fit_intercept=True).fit(X, y)

    assert model.set_params(fit_intercept=True) is model
    assert model.predict(X).shape == y.shape

    assert model.set_params() is model
    assert model.predict(X).shape == y.shape


def test_repr_shows_current_params() -> None:
    model = FakeRegressor(fit_intercept=True)
    assert repr(model) == "FakeRegressor(fit_intercept=True)"

    model.set_params(fit_intercept=False)
    assert repr(model) == "FakeRegressor(fit_intercept=False)"


def test_score_mse_uses_model_predictions() -> None:
    X = np.array([[0.0], [1.0]])
    y = np.array([1.0, 3.0])
    model = FakeRegressor().fit(X, y)

    assert model.score_mse(X, y) == pytest.approx(5.0)


@pytest.mark.parametrize("invalid_value", ["abc", 1])
def test_set_params_rejects_invalid_fit_intercept(
    regression_data: tuple[Array, Array],
    invalid_value: object,
) -> None:
    X, y = regression_data
    model = FakeRegressor(fit_intercept=True).fit(X, y)

    with pytest.raises(ValueError, match="fit_intercept"):
        model.set_params(fit_intercept=invalid_value)

    assert model.get_params()["fit_intercept"] is True
    assert model.predict(X).shape == y.shape
