"""TV3 · C07. Kiểm tra toàn luồng trên 6 mẫu, dự đoán [9, 11] và MSE dưới 1e-10."""

from typing import Any

import numpy as np
import pytest

from minisk.data import Dataset, DataSplit, train_test_split
from minisk.linear import LinearRegression
from minisk.metrics import mean_squared_error
from minisk.pipeline import Pipeline
from minisk.preprocessing import StandardScaler
from minisk.types import Array


@pytest.fixture
def split(regression_data: tuple[Array, Array]) -> DataSplit:
    """Chia sáu mẫu thành 4 hàng học và 2 hàng thử, giữ nguyên thứ tự."""
    X, y = regression_data
    return train_test_split(Dataset.from_arrays(X, y), test_size=2, shuffle=False, seed=42)


def record_fit_shapes(monkeypatch: pytest.MonkeyPatch, cls: Any) -> list[tuple[int, ...]]:
    """Ghi dạng của X mỗi lần cls.fit được gọi, sau đó vẫn chạy hàm fit thật."""
    real_fit = cls.fit
    shapes: list[tuple[int, ...]] = []

    def recording_fit(self: Any, X: Array, *args: Array, **kwargs: Array) -> Any:
        shapes.append(X.shape)
        return real_fit(self, X, *args, **kwargs)

    monkeypatch.setattr(cls, "fit", recording_fit)
    return shapes


def test_pipeline_predicts_unseen_samples(split: DataSplit) -> None:
    pipeline = Pipeline([StandardScaler()], LinearRegression())
    pipeline.fit(split.train.X, split.train.y)

    # Lượt hai phải giống lượt một, nếu khác thì predict đã làm thay đổi pipeline
    for _ in range(2):
        y_pred = pipeline.predict(split.test.X)
        np.testing.assert_allclose(y_pred, [9.0, 11.0], rtol=0, atol=1e-8)
        assert 0 <= mean_squared_error(split.test.y, y_pred) < 1e-10


def test_each_part_fits_once_on_train_only(
    split: DataSplit, monkeypatch: pytest.MonkeyPatch
) -> None:
    scaler_fits = record_fit_shapes(monkeypatch, StandardScaler)
    model_fits = record_fit_shapes(monkeypatch, LinearRegression)
    scaler = StandardScaler()
    model = LinearRegression()
    pipeline = Pipeline([scaler], model).fit(split.train.X, split.train.y)

    # Bỏ chuẩn hóa hoặc học cả tập thử vẫn ra [9, 11] nên phải kiểm từng thống kê đã học
    np.testing.assert_allclose(scaler.mean_, [1.5, 7.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(scaler.scale_, [np.sqrt(1.25), 1.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.coef_, [np.sqrt(5.0), 0.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.intercept_, 4.0, rtol=0, atol=1e-8)

    def learned_state() -> Array:
        return np.concatenate([scaler.mean_, scaler.scale_, model.coef_, [model.intercept_]])

    # So ngay sau từng lượt, vì lượt hai có thể vô tình khôi phục thay đổi của lượt một
    state = learned_state()
    for _ in range(2):
        pipeline.predict(split.test.X)
        np.testing.assert_array_equal(learned_state(), state)

    assert scaler_fits == [(4, 2)]
    assert model_fits == [(4, 2)]
