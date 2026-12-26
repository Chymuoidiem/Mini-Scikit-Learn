"""TV2 · B05, B06. Kiểm tra cột hằng và thống kê không đổi khi xử lý tập kiểm tra."""

import numpy as np
import pytest

from minisk.data import Dataset, train_test_split
from minisk.preprocessing import StandardScaler
from minisk.types import Array


def test_scaler_learns_stats_and_handles_constant_column(
    regression_data: tuple[Array, Array],
) -> None:
    X, _ = regression_data
    scaler = StandardScaler()

    assert scaler.fit(X[:4]) is scaler
    assert scaler.n_features_in_ == 2
    assert repr(scaler) == "StandardScaler()"
    np.testing.assert_allclose(scaler.mean_, [1.5, 7.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(scaler.scale_, [np.sqrt(1.25), 1.0], rtol=0, atol=1e-8)


def test_scaler_transform_preserves_shape_and_zeros_constant_column(
    regression_data: tuple[Array, Array],
) -> None:
    X, _ = regression_data
    scaler = StandardScaler().fit(X[:4])

    X_scaled = scaler.transform(X[:4])

    assert X_scaled.shape == (4, 2)
    assert X_scaled.dtype == np.float64
    np.testing.assert_allclose(
        X_scaled[:, 0],
        np.array([-1.5, -0.5, 0.5, 1.5]) / np.sqrt(1.25),
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_array_equal(X_scaled[:, 1], np.zeros(4, dtype=np.float64))


def test_transform_before_fit_raises(regression_data: tuple[Array, Array]) -> None:
    X, _ = regression_data
    with pytest.raises(RuntimeError, match="fit"):
        StandardScaler().transform(X[:2])


@pytest.mark.parametrize("n_columns", [1, 3])
def test_transform_rejects_wrong_column_count(
    regression_data: tuple[Array, Array],
    n_columns: int,
) -> None:
    X, _ = regression_data
    scaler = StandardScaler().fit(X[:4])

    with pytest.raises(ValueError, match=f"{n_columns} cột.*2 cột"):
        scaler.transform(np.ones((2, n_columns)))


def test_scaler_rejects_invalid_inputs() -> None:
    scaler = StandardScaler()
    with pytest.raises(ValueError):
        scaler.fit([[1.0, np.nan], [2.0, 3.0]])

    scaler.fit([[0.0, 7.0], [2.0, 7.0]])
    with pytest.raises(ValueError, match="2D"):
        scaler.transform([1.0, 7.0])


def test_scaler_handles_float_constant_column() -> None:
    X = np.array([[0.1], [0.1], [0.1]], dtype=np.float64)
    scaler = StandardScaler().fit(X)

    np.testing.assert_array_equal(scaler.mean_, np.array([0.1], dtype=np.float64))
    np.testing.assert_array_equal(scaler.scale_, np.array([1.0], dtype=np.float64))
    np.testing.assert_array_equal(
        scaler.transform(X),
        np.zeros((3, 1), dtype=np.float64),
    )


def test_transform_test_split_keeps_train_stats_and_inputs_unchanged(
    regression_data: tuple[Array, Array],
) -> None:
    dataset = Dataset.from_arrays(*regression_data)
    split = train_test_split(dataset, test_size=2, shuffle=False, seed=42)
    X_train = split.train.X
    X_test = split.test.X
    train_before = X_train.copy()
    test_before = X_test.copy()

    scaler = StandardScaler().fit(X_train)
    mean_snapshot = scaler.mean_.copy()
    scale_snapshot = scaler.scale_.copy()

    X_test_scaled = scaler.transform(X_test)
    extreme_scaled = scaler.transform(np.array([[100.0, -20.0]], dtype=np.float64))

    np.testing.assert_array_equal(scaler.mean_, mean_snapshot)
    np.testing.assert_array_equal(scaler.scale_, scale_snapshot)
    np.testing.assert_array_equal(X_train, train_before)
    np.testing.assert_array_equal(X_test, test_before)
    assert not np.shares_memory(X_test, X_test_scaled)
    np.testing.assert_allclose(
        X_test_scaled,
        np.array([[2.5 / np.sqrt(1.25), 0.0], [3.5 / np.sqrt(1.25), 0.0]]),
        rtol=0,
        atol=1e-8,
    )
    # Cột thứ hai dùng lại mean_=7 và scale_=1 đã học trên train thay vì học lại từ test
    np.testing.assert_allclose(extreme_scaled[:, 1], [-27.0], rtol=0, atol=1e-8)


def test_refit_overwrites_previous_statistics() -> None:
    scaler = StandardScaler().fit([[0.0, 7.0], [2.0, 7.0]])
    scaler.fit([[1.0, 2.0, 3.0], [3.0, 2.0, 7.0]])

    assert scaler.n_features_in_ == 3
    np.testing.assert_allclose(scaler.mean_, [2.0, 2.0, 5.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(scaler.scale_, [1.0, 1.0, 2.0], rtol=0, atol=1e-8)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_transform_rejects_non_finite_values(bad: float) -> None:
    scaler = StandardScaler().fit([[0.0, 7.0], [2.0, 7.0]])

    with pytest.raises(ValueError, match="NaN"):
        scaler.transform([[bad, 7.0]])
