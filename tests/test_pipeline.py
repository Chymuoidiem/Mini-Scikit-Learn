"""TV1 · A05, A13. Dùng đối tượng giả để kiểm tra thứ tự fit, transform và predict."""

from typing import Self

import numpy as np
import pytest

from minisk.base import Predictor, Transformer
from minisk.errors import InvalidDataError, NotFittedError
from minisk.pipeline import Pipeline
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
