"""TV2 · B03. Kiểm tra Dataset.from_arrays, độ dài và bản sao phòng thủ."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from minisk.data import Dataset, DataSplit
from minisk.types import Array


def test_dataset_from_arrays_and_len(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    dataset = Dataset.from_arrays(X, y)

    assert len(dataset) == 6
    np.testing.assert_array_equal(dataset.X, X)
    np.testing.assert_array_equal(dataset.y, y)


def test_dataset_keeps_copy_when_source_changes(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    expected_X = X.copy()
    expected_y = y.copy()
    dataset = Dataset.from_arrays(X, y)

    X[0, 0] = 999.0
    y[0] = -999.0

    np.testing.assert_array_equal(dataset.X, expected_X)
    np.testing.assert_array_equal(dataset.y, expected_y)


def test_dataset_properties_return_copies(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    dataset = Dataset.from_arrays(X, y)

    X_copy = dataset.X
    y_copy = dataset.y
    X_copy[0, 0] = -100.0
    y_copy[0] = -100.0

    assert dataset.X[0, 0] == 0.0
    assert dataset.y[0] == 1.0


def test_dataset_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        Dataset.from_arrays([[1.0, np.nan]], [1.0])


def test_datasplit_is_frozen(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    train = Dataset.from_arrays(X[:4], y[:4])
    test = Dataset.from_arrays(X[4:], y[4:])
    split = DataSplit(train=train, test=test)

    assert len(split.train) == 4
    assert len(split.test) == 2

    with pytest.raises(FrozenInstanceError):
        split.train = test  # type: ignore[misc]
