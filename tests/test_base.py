"""TV1 · A02, A03, A12. Kiểm tra giao diện, tham số và trạng thái mô hình."""

from typing import Self

import numpy as np
import pytest

from minisk.base import Classifier, Estimator, Predictor, Regressor, Transformer
from minisk.errors import InvalidDataError, NotFittedError
from minisk.mixins import ReprMixin
from minisk.types import Array
from minisk.validation import check_X_y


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


class FakeClassifier(Classifier):
    """Trả điểm định sẵn để kiểm tra riêng cách predict chọn nhãn."""

    def __init__(self, scores: Array) -> None:
        super().__init__()
        self.scores = scores

    def fit(self, X: Array, y: Array) -> Self:
        self._is_fitted = False
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self._is_fitted = True
        return self

    def _class_scores(self, X: Array) -> Array:
        return self.scores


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


def test_repr_mixin_works_directly_and_through_transformer() -> None:
    class FakeEncoder(ReprMixin):
        pass

    assert repr(FakeEncoder()) == "FakeEncoder()"
    assert repr(FakeTransformer()) == "FakeTransformer()"
    assert FakeTransformer.__repr__ is ReprMixin.__repr__


def test_classifier_requires_class_scores() -> None:
    with pytest.raises(TypeError, match="_class_scores"):
        Classifier()  # type: ignore[abstract]


def test_classifier_maps_columns_to_labels_and_breaks_ties() -> None:
    scores = np.array([[0.0, 3.0], [2.0, 1.0], [1.0, 1.0]])
    model = FakeClassifier(scores)
    assert model.fit(np.array([[0.0], [1.0]]), np.array([8.0, 2.0])) is model

    result = model.predict(np.array([[5.0], [6.0], [7.0]]))

    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [8.0, 2.0, 2.0])


def test_classifier_rejects_predict_before_fit() -> None:
    model = FakeClassifier(np.array([[0.0, 1.0]]))
    with pytest.raises(NotFittedError):
        model.predict(np.array([[1.0]]))


def test_classifier_rejects_wrong_feature_count() -> None:
    model = FakeClassifier(np.array([[0.0, 1.0]]))
    model.fit(np.array([[0.0], [1.0]]), np.array([2.0, 8.0]))
    with pytest.raises(InvalidDataError):
        model.predict(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("shape", [(2,), (1, 3), (2, 2)])
def test_classifier_rejects_wrong_score_shape(shape: tuple[int, ...]) -> None:
    model = FakeClassifier(np.zeros(shape))
    model.fit(np.array([[0.0], [1.0]]), np.array([2.0, 8.0]))
    with pytest.raises(InvalidDataError, match="Ma trận điểm"):
        model.predict(np.array([[2.0]]))