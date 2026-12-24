"""TV2 · B04, B07. Kiểm tra seed, chỉ số rời nhau và cặp X, y sau khi chia."""

import numpy as np
import pytest

from minisk.data import Dataset, DataSplit, train_test_split
from minisk.types import Array


def test_train_test_split_ordered_six_samples(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    dataset = Dataset.from_arrays(X, y)

    split = train_test_split(dataset, test_size=2, shuffle=False, seed=42)

    assert isinstance(split, DataSplit)
    assert len(split.train) == 4
    assert len(split.test) == 2
    np.testing.assert_array_equal(split.train.X, X[:4])
    np.testing.assert_array_equal(split.train.y, np.array([1.0, 3.0, 5.0, 7.0]))
    np.testing.assert_array_equal(split.test.X, np.array([[4.0, 7.0], [5.0, 7.0]]))
    np.testing.assert_array_equal(split.test.y, np.array([9.0, 11.0]))


def test_train_test_split_shuffle_is_reproducible(regression_data: tuple[Array, Array]) -> None:
    dataset = Dataset.from_arrays(*regression_data)

    first = train_test_split(dataset, test_size=2, shuffle=True, seed=42)
    second = train_test_split(dataset, test_size=2, shuffle=True, seed=42)

    np.testing.assert_array_equal(first.train.X, second.train.X)
    np.testing.assert_array_equal(first.train.y, second.train.y)
    np.testing.assert_array_equal(first.test.X, second.test.X)
    np.testing.assert_array_equal(first.test.y, second.test.y)


def test_train_test_split_float_test_size(regression_data: tuple[Array, Array]) -> None:
    dataset = Dataset.from_arrays(*regression_data)

    split = train_test_split(dataset, test_size=0.25, shuffle=False, seed=42)

    assert len(split.train) == 4
    assert len(split.test) == 2
    np.testing.assert_array_equal(split.test.y, np.array([9.0, 11.0]))


@pytest.mark.parametrize("test_size", [0, 6])
def test_train_test_split_rejects_empty_splits(
    regression_data: tuple[Array, Array],
    test_size: int,
) -> None:
    dataset = Dataset.from_arrays(*regression_data)

    with pytest.raises(ValueError):
        train_test_split(dataset, test_size=test_size)


@pytest.mark.parametrize("bad_size", [True, False, 0.0, 1.0, 1.2, -0.5, np.nan, np.inf])
def test_train_test_split_rejects_invalid_test_size(
    regression_data: tuple[Array, Array],
    bad_size: int | float,
) -> None:
    dataset = Dataset.from_arrays(*regression_data)

    with pytest.raises(ValueError):
        train_test_split(dataset, test_size=bad_size)


def test_train_test_split_rejects_invalid_dataset(regression_data: tuple[Array, Array]) -> None:
    with pytest.raises(TypeError):
        train_test_split(regression_data, test_size=2)  # type: ignore[arg-type]


def test_train_test_split_rejects_single_sample_dataset() -> None:
    dataset = Dataset.from_arrays([[0.0, 7.0]], [1.0])

    with pytest.raises(ValueError):
        train_test_split(dataset, test_size=1)
