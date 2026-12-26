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


@pytest.mark.parametrize(
    ("test_size", "expected_test"),
    [(1, 1), (2, 2), (3, 3), (5, 5), (0.25, 2), (0.5, 3)],
)
@pytest.mark.parametrize("shuffle", [False, True])
def test_split_partitions_samples_and_preserves_xy_pairs(
    regression_data: tuple[Array, Array],
    test_size: int | float,
    expected_test: int,
    shuffle: bool,
) -> None:
    X, _ = regression_data
    dataset = Dataset.from_arrays(*regression_data)

    split = train_test_split(dataset, test_size=test_size, shuffle=shuffle, seed=42)

    assert len(split.test) == expected_test
    assert len(split.train) == len(dataset) - expected_test

    train_keys = set(split.train.X[:, 0].tolist())
    test_keys = set(split.test.X[:, 0].tolist())
    all_keys = set(X[:, 0].tolist())
    assert train_keys.isdisjoint(test_keys)
    assert train_keys | test_keys == all_keys

    for part in (split.train, split.test):
        np.testing.assert_array_equal(part.y, 2.0 * part.X[:, 0] + 1.0)


@pytest.mark.parametrize("seed", [0, 7, 42, 2026])
def test_same_seed_yields_identical_shuffled_splits(
    regression_data: tuple[Array, Array],
    seed: int,
) -> None:
    dataset = Dataset.from_arrays(*regression_data)

    first = train_test_split(dataset, test_size=2, shuffle=True, seed=seed)
    second = train_test_split(dataset, test_size=2, shuffle=True, seed=seed)

    np.testing.assert_array_equal(first.train.X, second.train.X)
    np.testing.assert_array_equal(first.train.y, second.train.y)
    np.testing.assert_array_equal(first.test.X, second.test.X)
    np.testing.assert_array_equal(first.test.y, second.test.y)


def test_different_seeds_change_shuffled_order() -> None:
    x = np.arange(20, dtype=np.float64)
    dataset = Dataset.from_arrays(np.column_stack((x, x + 1.0)), 3.0 * x - 1.0)

    split_a = train_test_split(dataset, test_size=5, shuffle=True, seed=1)
    split_b = train_test_split(dataset, test_size=5, shuffle=True, seed=2)

    assert not np.array_equal(split_a.train.X, split_b.train.X)
    np.testing.assert_array_equal(split_a.test.y, 3.0 * split_a.test.X[:, 0] - 1.0)
