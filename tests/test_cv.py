"""TV1 · A16. Kiểm vòng đời, ghép hàng và điểm của từng fold."""

from typing import Self

import numpy as np
import pytest

from minisk.base import Predictor
from minisk.errors import InvalidDataError
from minisk.linear import LinearRegression
from minisk.metrics import neg_mse
from minisk.model_selection import KFold, SupervisedTask, cross_val_score
from minisk.pipeline import Pipeline
from minisk.preprocessing import StandardScaler
from minisk.types import Array, Params


class RecordingModel:
    """Cột đầu là ID giả. Nhãn bằng ID + 100 để phát hiện ghép nhầm hàng."""

    def __init__(self) -> None:
        self.fit_ids: list[Array] = []
        self.predict_ids: list[Array] = []

    def fit(self, X: Array, y: Array) -> Self:
        np.testing.assert_array_equal(y, X[:, 0] + 100)
        self.fit_ids.append(X[:, 0].copy())
        return self

    def predict(self, X: Array) -> Array:
        self.predict_ids.append(X[:, 0].copy())
        return X[:, 0]


@pytest.mark.parametrize("shuffle", [False, True])
def test_cv_builds_once_per_fold_and_keeps_validation_out(shuffle: bool) -> None:
    X = np.arange(10.0).reshape(-1, 1)
    y = X[:, 0] + 100
    cv = KFold(3, shuffle=shuffle, seed=42)
    params: Params = {"k": 3}
    models: list[RecordingModel] = []
    calls: list[Array] = []

    def build(config: Params) -> RecordingModel:
        assert config.pop("k") == 3
        models.append(RecordingModel())
        return models[-1]

    def metric(truth: Array, pred: Array) -> float:
        np.testing.assert_array_equal(truth, pred + 100)
        calls.append(pred.copy())
        return float(len(calls)) / 4

    scores = cross_val_score(SupervisedTask(build, metric), params, X, y, cv)
    assert scores == (0.25, 0.5, 0.75)
    assert params == {"k": 3}
    assert len(models) == len(calls) == len(set(models)) == 3
    for model, ids, (train, val) in zip(models, calls, cv.split(len(X)), strict=True):
        assert len(model.fit_ids) == len(model.predict_ids) == 1
        np.testing.assert_array_equal(model.fit_ids[0], train)
        np.testing.assert_array_equal(model.predict_ids[0], val)
        np.testing.assert_array_equal(ids, val)
        assert np.intersect1d(model.fit_ids[0], model.predict_ids[0]).size == 0


def test_cv_fits_fresh_pipeline_and_scaler_on_train_only() -> None:
    X = np.arange(4.0).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    pipes: list[Pipeline] = []

    def build(params: Params) -> Pipeline:
        intercept = params["fit_intercept"]
        assert isinstance(intercept, bool)
        pipe = Pipeline([StandardScaler()], LinearRegression(fit_intercept=intercept))
        pipes.append(pipe)
        return pipe

    task = SupervisedTask(build, neg_mse)
    scores = cross_val_score(task, {"fit_intercept": True}, X, y, KFold(2, shuffle=False))
    np.testing.assert_allclose(scores, (0.0, 0.0), atol=1e-10, rtol=0)
    first, second = pipes
    assert first is not second and first.model is not second.model
    a, b = first.steps[0], second.steps[0]
    assert isinstance(a, StandardScaler) and isinstance(b, StandardScaler) and a is not b
    np.testing.assert_allclose(a.mean_, [2.5])
    np.testing.assert_allclose(b.mean_, [0.5])


def test_supervised_requires_y_before_build_or_predict() -> None:
    X = np.ones((4, 1))

    def unexpected_build(params: Params) -> Predictor:
        pytest.fail("Không được tạo mô hình khi thiếu y")

    task = SupervisedTask(unexpected_build, neg_mse)
    with pytest.raises(InvalidDataError, match="y"):
        cross_val_score(task, {}, X, None, KFold(2))
    model = RecordingModel()
    with pytest.raises(InvalidDataError, match="y"):
        task.score(model, X, None)
    assert not model.predict_ids


def test_cv_rejects_misaligned_y() -> None:
    task = SupervisedTask(lambda p: RecordingModel(), neg_mse)
    with pytest.raises(InvalidDataError, match="y"):
        cross_val_score(task, {}, np.ones((4, 1)), np.ones(5), KFold(2))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_cv_reports_fold_and_params_for_nonfinite_score(bad: float) -> None:
    X = np.arange(4.0).reshape(-1, 1)
    values = iter((0.5, bad))
    task = SupervisedTask(lambda p: RecordingModel(), lambda truth, pred: next(values))
    with pytest.raises(InvalidDataError, match="Fold 2.*'k': 3.*hữu hạn"):
        cross_val_score(task, {"k": 3}, X, X[:, 0] + 100, KFold(2))


def test_cv_accepts_another_strategy_without_y() -> None:
    class NoLabelTask:
        def train(self, params: Params, X: Array, y: Array | None) -> Predictor:
            assert y is None
            return RecordingModel().fit(X, X[:, 0] + 100)

        def score(self, model: Predictor, X: Array, y: Array | None) -> float:
            assert y is None
            return float(model.predict(X).mean())

    X = np.arange(4.0).reshape(-1, 1)
    scores = cross_val_score(NoLabelTask(), {}, X, None, KFold(2, shuffle=False))
    assert scores == (0.5, 2.5)
