"""TV1 · A05, A13, A15. Kiểm tra Pipeline với lớp giả và mô hình thật."""

from typing import Self
from unittest.mock import patch

import numpy as np
import pytest

from minisk.base import Predictor, Transformer
from minisk.cluster import KMeans
from minisk.errors import InvalidDataError, NotFittedError
from minisk.linear import LinearRegression
from minisk.mixins import ReprMixin
from minisk.naive_bayes import GaussianNB
from minisk.neighbors import KNeighborsClassifier
from minisk.pipeline import Pipeline
from minisk.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from minisk.types import Array


class FakeTransformer(Transformer):
    def __init__(
        self, calls: list[str], name: str, *, factor: float = 1.0, offset: float = 0.0
    ) -> None:
        self.calls = calls
        self.name = name
        self.factor = factor
        self.offset = offset
        self.fit_input: Array | None = None
        self.fail_fit = False

    def fit(self, X: Array) -> Self:
        self.calls.append(f"{self.name}.fit")
        if self.fail_fit:
            raise ValueError("Bước biến đổi không học được.")
        self.fit_input = X.copy()
        return self

    def transform(self, X: Array) -> Array:
        self.calls.append(f"{self.name}.transform")
        assert self.fit_input is not None
        return X * self.factor + self.offset


class FakePredictor:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.fit_input: tuple[Array, Array] | None = None
        self.fail_fit = False

    def fit(self, X: Array, y: Array) -> Self:
        self.calls.append("model.fit")
        if self.fail_fit:
            raise ValueError("Mô hình không học được.")
        self.fit_input = X.copy(), y.copy()
        return self

    def predict(self, X: Array) -> Array:
        self.calls.append("model.predict")
        assert self.fit_input is not None
        return X[:, 0]


def test_pipeline_with_no_steps_matches_the_model(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    calls: list[str] = []
    model = FakePredictor(calls)
    pipeline = Pipeline([], model)
    predictor: Predictor = pipeline

    assert predictor.fit(X, y) is pipeline
    np.testing.assert_array_equal(predictor.predict(X), X[:, 0])
    assert calls == ["model.fit", "model.predict"]
    assert model.fit_input is not None
    np.testing.assert_array_equal(model.fit_input[0], X)
    np.testing.assert_array_equal(model.fit_input[1], y)


def test_pipeline_fits_each_step_in_order_and_predict_does_not_fit(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    calls: list[str] = []
    add = FakeTransformer(calls, "add", offset=2)
    scale = FakeTransformer(calls, "scale", factor=3)
    model = FakePredictor(calls)
    pipeline = Pipeline([add, scale], model)

    pipeline.fit(X[:4], y[:4])
    assert calls == ["add.fit", "add.transform", "scale.fit", "scale.transform", "model.fit"]
    np.testing.assert_array_equal(add.fit_input, X[:4])
    np.testing.assert_array_equal(scale.fit_input, X[:4] + 2)
    assert model.fit_input is not None
    np.testing.assert_array_equal(model.fit_input[0], (X[:4] + 2) * 3)
    np.testing.assert_array_equal(model.fit_input[1], y[:4])

    calls.clear()
    expected = (X[4:, 0] + 2) * 3
    np.testing.assert_array_equal(pipeline.predict(X[4:]), expected)
    np.testing.assert_array_equal(pipeline.predict(X[4:]), expected)
    assert calls == ["add.transform", "scale.transform", "model.predict"] * 2


def test_pipeline_keeps_its_own_step_tuple_and_exposes_read_only_properties() -> None:
    calls: list[str] = []
    original = FakeTransformer(calls, "original")
    model = FakePredictor(calls)
    steps: list[Transformer] = [original]
    pipeline = Pipeline(steps, model)

    steps.clear()

    assert pipeline.steps == (original,)
    assert pipeline.model is model
    assert repr(pipeline).startswith("Pipeline(steps=")
    for name, value in (("steps", ()), ("model", FakePredictor(calls))):
        with pytest.raises(AttributeError):
            setattr(pipeline, name, value)


def test_pipeline_rejects_predict_before_fit(regression_data: tuple[Array, Array]) -> None:
    X, _ = regression_data
    calls: list[str] = []
    pipeline = Pipeline([FakeTransformer(calls, "step")], FakePredictor(calls))

    with pytest.raises(RuntimeError, match="fit"):
        pipeline.predict(X)

    assert calls == []


@pytest.mark.parametrize("failure", ["step", "model", "validation"])
@pytest.mark.parametrize("fitted_first", [False, True])
def test_failed_fit_blocks_predict_until_the_next_successful_fit(
    regression_data: tuple[Array, Array], failure: str, fitted_first: bool
) -> None:
    X, y = regression_data
    calls: list[str] = []
    step = FakeTransformer(calls, "step")
    model = FakePredictor(calls)
    pipeline = Pipeline([step], model)
    if fitted_first:
        pipeline.fit(X, y)

    step.fail_fit = failure == "step"
    model.fail_fit = failure == "model"
    fit_targets = y[:-1] if failure == "validation" else y
    with pytest.raises(ValueError):
        pipeline.fit(X, fit_targets)

    calls.clear()
    with pytest.raises(RuntimeError, match="fit"):
        pipeline.predict(X)
    assert calls == []

    step.fail_fit = False
    model.fail_fit = False
    assert pipeline.fit(X, y) is pipeline
    np.testing.assert_array_equal(pipeline.predict(X), X[:, 0])


def test_pipeline_validates_predict_input_before_transforming(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    calls: list[str] = []
    pipeline = Pipeline([FakeTransformer(calls, "step")], FakePredictor(calls)).fit(X, y)
    calls.clear()

    with pytest.raises(ValueError, match="2D"):
        pipeline.predict(X[:, 0])

    assert calls == []


def test_get_params_returns_a_fresh_mapping() -> None:
    calls: list[str] = []
    step = FakeTransformer(calls, "step")
    model = FakePredictor(calls)
    pipeline = Pipeline([step], model)

    params = pipeline.get_params()
    assert params == {"steps": (step,), "model": model}
    params.clear()

    assert pipeline.get_params() == {"steps": (step,), "model": model}
    assert pipeline.steps == (step,)
    assert pipeline.model is model


def test_unchanged_params_keep_fit(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    calls: list[str] = []
    step = FakeTransformer(calls, "add", offset=2)
    model = FakePredictor(calls)
    pipeline = Pipeline([step], model).fit(X, y)

    assert pipeline.set_params() is pipeline
    pipeline.set_params(steps=None, model=None)
    pipeline.set_params(steps=[step], model=model)
    np.testing.assert_array_equal(pipeline.predict(X), X[:, 0] + 2)


def test_replacing_model_keeps_steps_and_requires_refit(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    calls: list[str] = []
    step = FakeTransformer(calls, "add", offset=2)
    pipeline = Pipeline([step], FakePredictor(calls)).fit(X, y)
    new_model = FakePredictor(calls)
    calls.clear()

    assert pipeline.set_params(model=new_model) is pipeline
    assert pipeline.steps == (step,)
    assert pipeline.model is new_model
    with pytest.raises(NotFittedError):
        pipeline.predict(X)
    assert calls == []

    pipeline.fit(X, y)
    assert new_model.fit_input is not None
    np.testing.assert_array_equal(pipeline.predict(X), X[:, 0] + 2)


def test_empty_steps_remove_transformers_and_require_refit(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    calls: list[str] = []
    model = FakePredictor(calls)
    pipeline = Pipeline([FakeTransformer(calls, "add", offset=2)], model).fit(X, y)

    pipeline.set_params(steps=())
    assert pipeline.steps == ()
    assert pipeline.model is model
    with pytest.raises(NotFittedError):
        pipeline.predict(X)
    np.testing.assert_array_equal(pipeline.fit(X, y).predict(X), X[:, 0])


def test_replace_both_and_keep_step_order(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    calls: list[str] = []
    pipeline = Pipeline([], FakePredictor(calls)).fit(X, y)
    add = FakeTransformer(calls, "add", offset=2)
    scale = FakeTransformer(calls, "scale", factor=3)
    steps = [add, scale]
    model = FakePredictor(calls)

    pipeline.set_params(steps=steps, model=model)
    steps.clear()
    assert pipeline.steps == (add, scale)
    assert pipeline.model is model
    np.testing.assert_array_equal(pipeline.fit(X, y).predict(X), (X[:, 0] + 2) * 3)

    pipeline.set_params(steps=[scale, add])
    with pytest.raises(NotFittedError):
        pipeline.predict(X)
    np.testing.assert_array_equal(pipeline.fit(X, y).predict(X), X[:, 0] * 3 + 2)


@pytest.mark.parametrize("bad_key", ["steps", "text", "model", "unknown"])
def test_rejected_config_keeps_both_components_and_fit(
    regression_data: tuple[Array, Array], bad_key: str
) -> None:
    X, y = regression_data
    calls: list[str] = []
    step = FakeTransformer(calls, "add", offset=2)
    model = FakePredictor(calls)
    pipeline = Pipeline([step], model).fit(X, y)

    if bad_key == "steps":
        with pytest.raises(InvalidDataError):
            pipeline.set_params(steps=[step, object()], model=FakePredictor(calls))
    elif bad_key == "text":
        with pytest.raises(InvalidDataError):
            pipeline.set_params(steps="", model=FakePredictor(calls))
    elif bad_key == "model":
        with pytest.raises(InvalidDataError):
            pipeline.set_params(steps=(), model=step)
    else:
        with pytest.raises(TypeError):
            pipeline.set_params(steps=(), unknown=True)

    assert pipeline.steps == (step,)
    assert pipeline.model is model
    np.testing.assert_array_equal(pipeline.predict(X), X[:, 0] + 2)


@pytest.mark.parametrize("depth", [0, 1, 2], ids=["self", "two_pipelines", "three_pipelines"])
def test_model_cycle_is_rejected_without_changing_fitted_pipeline(
    regression_data: tuple[Array, Array], depth: int
) -> None:
    X, y = regression_data
    calls: list[str] = []
    step = FakeTransformer(calls, "add", offset=2)
    model = FakePredictor(calls)
    pipeline = Pipeline([step], model).fit(X, y)
    candidate = pipeline
    for _ in range(depth):
        candidate = Pipeline([], candidate)

    with pytest.raises(InvalidDataError, match="vòng tham chiếu"):
        pipeline.set_params(steps=(), model=candidate)

    assert pipeline.steps == (step,)
    assert pipeline.model is model
    np.testing.assert_array_equal(pipeline.predict(X), X[:, 0] + 2)


def test_nested_pipeline_without_cycle_can_be_used_as_model(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    calls: list[str] = []
    add = FakeTransformer(calls, "add", offset=2)
    scale = FakeTransformer(calls, "scale", factor=3)
    inner = Pipeline([scale], FakePredictor(calls))
    outer = Pipeline([add], FakePredictor(calls)).fit(X, y)

    outer.set_params(model=inner)
    with pytest.raises(NotFittedError):
        outer.predict(X)
    np.testing.assert_array_equal(outer.fit(X, y).predict(X), (X[:, 0] + 2) * 3)


def test_real_pipeline_encodes_y_separately_and_swaps_model() -> None:
    X = np.array([[0.0], [2.0], [8.0], [10.0]])
    query = np.array([[1.0], [9.0]])
    labels = ["b", "b", "a", "a"]
    encoder = LabelEncoder().fit(labels)
    y = encoder.transform(labels)
    np.testing.assert_array_equal(y, [1, 1, 0, 0])

    standard, minmax = StandardScaler(), MinMaxScaler()
    knn = KNeighborsClassifier(n_neighbors=1)
    pipe = Pipeline((standard, minmax), knn)
    with (
        patch.object(standard, "fit", wraps=standard.fit) as fit_standard,
        patch.object(minmax, "fit", wraps=minmax.fit) as fit_minmax,
        patch.object(knn, "fit", wraps=knn.fit) as fit_knn,
    ):
        assert pipe.fit(X, y) is pipe
        for _ in range(2):
            assert encoder.inverse_transform(pipe.predict(query)) == ["b", "a"]
        pipe.predict(np.array([[1000.0]]))
        fit_standard.assert_called_once()
        fit_minmax.assert_called_once()
        fit_knn.assert_called_once()
        np.testing.assert_array_equal(fit_standard.call_args.args[0], X)
        np.testing.assert_allclose(fit_minmax.call_args.args[0], (X - 5) / np.sqrt(17))
        np.testing.assert_allclose(knn.X_train_, X / 10)
        np.testing.assert_array_equal(knn.y_train_, y)
        np.testing.assert_allclose(standard.mean_, [5.0])
        np.testing.assert_allclose(standard.scale_, [np.sqrt(17)])
        np.testing.assert_allclose(minmax.data_min_, [-5 / np.sqrt(17)])
        np.testing.assert_allclose(minmax.range_, [10 / np.sqrt(17)])

    nb = GaussianNB().fit(X, y)
    pipe.set_params(model=nb)
    assert pipe.steps == (standard, minmax)
    assert pipe.model is nb
    with pytest.raises(NotFittedError):
        pipe.predict(query)
    pipe.fit(X, y)
    np.testing.assert_allclose(nb.theta_, [[0.9], [0.1]])
    for _ in range(2):
        assert encoder.inverse_transform(pipe.predict(query)) == ["b", "a"]


def test_real_preprocessors_use_repr_mixin_after_fit() -> None:
    scaler = MinMaxScaler().fit(np.array([[0.0], [2.0]]))
    encoder = LabelEncoder().fit(["b", "a"])
    for obj in (scaler, encoder):
        assert type(obj).__repr__ is ReprMixin.__repr__
        assert repr(obj) == f"{type(obj).__name__}()"


def test_real_and_fake_models_share_predictor_api() -> None:
    X = np.array([[0.0], [2.0], [8.0], [10.0]])
    y = np.array([2.0, 2.0, 8.0, 8.0])
    models: list[Predictor] = [
        LinearRegression(),
        KNeighborsClassifier(n_neighbors=1),
        GaussianNB(),
        KMeans(n_clusters=2, seed=42),
        FakePredictor([]),
    ]
    for model in models:
        assert model.fit(X, y) is model
        result = model.predict(X)
        assert result.shape == (len(X),)
        assert np.isfinite(result).all()
