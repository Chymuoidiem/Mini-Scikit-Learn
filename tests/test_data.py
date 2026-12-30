"""TV2 · B03, B13. Kiểm tra Dataset, bản sao phòng thủ và giao thức container."""

import inspect
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from minisk.data import Dataset, DataSplit
from minisk.errors import InvalidDataError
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


def test_dataset_iter_yields_row_copies(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    dataset = Dataset.from_arrays(X, y)

    it = iter(dataset)
    assert inspect.isgenerator(it)
    first_x, first_y = next(it)
    np.testing.assert_array_equal(first_x, X[0])
    assert first_y == float(y[0])

    first_x[0] = 999.0
    assert dataset.X[0, 0] == 0.0
    remaining = list(it)
    assert len(remaining) == 5
    np.testing.assert_array_equal(remaining[-1][0], X[-1])
    assert remaining[-1][1] == float(y[-1])


def test_dataset_contains_checks_pair_and_bad_items(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    dataset = Dataset.from_arrays(X, y)

    assert (X[0], y[0]) in dataset
    assert ([0, 7], 1) in dataset
    assert (X[0], y[1]) not in dataset
    assert (X[0], 999.0) not in dataset
    assert ([0.0, 7.0, 3.0], 1.0) not in dataset
    assert (np.array([[0.0, 7.0]]), 1.0) not in dataset
    assert (X[0], np.array([1.0])) not in dataset
    assert ([True, False], 1.0) not in dataset
    assert (X[0], True) not in dataset
    assert ([np.nan, 7.0], 1.0) not in dataset
    assert ([complex(0, 0), 7.0], 1.0) not in dataset
    assert (["a", "b"], 1.0) not in dataset
    assert (X[0],) not in dataset
    assert "không phải cặp mẫu" not in dataset


def test_dataset_contains_rejects_mixed_bool_complex_object_and_strings(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    dataset = Dataset.from_arrays(X, y)

    assert ([0, 7], np.array(1.0)) in dataset
    assert ([False, 7.0], 1.0) not in dataset
    assert ([np.bool_(False), 7.0], 1.0) not in dataset
    assert ((False, 7.0), 1.0) not in dataset
    assert (np.array([False, 7.0], dtype=object), 1.0) not in dataset
    assert (np.array([complex(0, 0), 7.0], dtype=object), 1.0) not in dataset
    assert (X[0], np.bool_(True)) not in dataset
    assert (X[0], np.array(True, dtype=object)) not in dataset
    assert (X[0], np.array(complex(1, 0), dtype=object)) not in dataset
    assert ([0, 7], "1") not in dataset
    assert (["0", "7"], 1) not in dataset
    assert (np.array(["0", "7"]), 1) not in dataset
    assert (X[0], b"1") not in dataset
    assert ("07", 1.0) not in dataset


def test_dataset_add_concatenates_without_mutating_sources(
    regression_data: tuple[Array, Array],
) -> None:
    X, y = regression_data
    first = Dataset.from_arrays(X[:4], y[:4])
    second = Dataset.from_arrays(X[4:], y[4:])

    merged = first + second
    assert len(merged) == 6
    assert len(first) == 4
    assert len(second) == 2
    np.testing.assert_array_equal(merged.X, X)
    np.testing.assert_array_equal(merged.y, y)


def test_dataset_add_rejects_mismatched_columns_and_other_type() -> None:
    left = Dataset.from_arrays([[1.0, 2.0]], [3.0])
    right = Dataset.from_arrays([[1.0, 2.0, 3.0]], [4.0])

    with pytest.raises(InvalidDataError, match="2 cột.*3 cột"):
        _ = left + right

    with pytest.raises(TypeError):
        _ = left + 123


def test_dataset_repr_is_compact(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    dataset = Dataset.from_arrays(X, y)

    assert repr(dataset) == "Dataset(n_samples=6, n_features=2)"
