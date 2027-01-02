"""TV2 · B15. Kiểm tra KFold frozen, generator, chia phần dư đều và tái lập RNG."""

import inspect
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from minisk.errors import InvalidDataError
from minisk.model_selection import KFold


def test_kfold_defaults_frozen_and_hashable() -> None:
    cv = KFold()
    assert cv.n_splits == 5
    assert cv.shuffle is True
    assert cv.seed == 42
    assert cv == KFold(n_splits=5, shuffle=True, seed=42)
    assert hash(cv) == hash(KFold(n_splits=5, shuffle=True, seed=42))

    with pytest.raises(FrozenInstanceError):
        cv.n_splits = 3  # type: ignore[misc]


def test_kfold_ten_samples_three_folds_unshuffled_hand_check() -> None:
    cv = KFold(n_splits=3, shuffle=False)
    it = cv.split(10)
    assert inspect.isgenerator(it)

    folds = list(it)
    assert len(folds) == 3
    expected_val = [
        np.array([0, 1, 2, 3], dtype=np.intp),
        np.array([4, 5, 6], dtype=np.intp),
        np.array([7, 8, 9], dtype=np.intp),
    ]
    assert [len(val) for _, val in folds] == [4, 3, 3]
    all_ids = np.arange(10, dtype=np.intp)
    for (train_idx, val_idx), exp_val in zip(folds, expected_val, strict=True):
        assert train_idx.dtype == np.intp
        assert val_idx.dtype == np.intp
        np.testing.assert_array_equal(val_idx, exp_val)
        expected_train = all_ids[~np.isin(all_ids, exp_val)]
        np.testing.assert_array_equal(train_idx, expected_train)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize(
    ("n_samples", "n_splits"),
    [(10, 3), (11, 3), (10, 5), (10, 10), (120, 5)],
)
def test_kfold_each_id_validated_once_and_disjoint(
    shuffle: bool, n_samples: int, n_splits: int
) -> None:
    cv = KFold(n_splits=n_splits, shuffle=shuffle, seed=42)
    folds = list(cv.split(n_samples))
    assert len(folds) == n_splits
    val_sizes = [len(val_idx) for _, val_idx in folds]
    assert max(val_sizes) - min(val_sizes) <= 1

    seen_val: list[int] = []
    expected = np.arange(n_samples, dtype=np.intp)
    for train_idx, val_idx in folds:
        assert train_idx.size > 0
        assert val_idx.size > 0
        assert np.intersect1d(train_idx, val_idx).size == 0
        np.testing.assert_array_equal(np.sort(np.concatenate((train_idx, val_idx))), expected)
        seen_val.extend(val_idx.tolist())

    assert sorted(seen_val) == list(range(n_samples))


def test_kfold_shuffle_reproducible_and_global_rng_untouched() -> None:
    cv = KFold(n_splits=3, shuffle=True, seed=42)
    first = list(cv.split(10))

    np.random.seed(123)
    expected_rand = np.random.random()
    np.random.seed(123)
    second = list(cv.split(10))
    actual_rand = np.random.random()

    assert expected_rand == actual_rand
    for (t1, v1), (t2, v2) in zip(first, second, strict=True):
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(v1, v2)

    other = list(KFold(n_splits=3, shuffle=True, seed=99).split(10))
    assert any(not np.array_equal(v1, v2) for (_, v1), (_, v2) in zip(first, other, strict=True))


def test_kfold_yielded_indices_are_independent_copies() -> None:
    cv = KFold(n_splits=3, shuffle=False)
    it = cv.split(10)
    first_train, first_val = next(it)
    first_train[0] = 999
    first_val[0] = -999

    second_train, second_val = next(it)
    np.testing.assert_array_equal(second_val, [4, 5, 6])
    np.testing.assert_array_equal(second_train, [0, 1, 2, 3, 7, 8, 9])

    fresh_first_train, fresh_first_val = next(cv.split(10))
    np.testing.assert_array_equal(fresh_first_val, [0, 1, 2, 3])
    np.testing.assert_array_equal(fresh_first_train, [4, 5, 6, 7, 8, 9])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_splits": 1}, "n_splits"),
        ({"n_splits": 0}, "n_splits"),
        ({"n_splits": -2}, "n_splits"),
        ({"n_splits": True}, "n_splits"),
        ({"n_splits": False}, "n_splits"),
        ({"n_splits": 2.5}, "n_splits"),
        ({"n_splits": "3"}, "n_splits"),
        ({"shuffle": 1}, "shuffle"),
        ({"shuffle": 0}, "shuffle"),
        ({"shuffle": "true"}, "shuffle"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": False}, "seed"),
        ({"seed": 1.5}, "seed"),
    ],
)
def test_kfold_rejects_invalid_params(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(InvalidDataError, match=match):
        KFold(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_n", [0, -5, True, False, 10.0, "10", 2])
def test_kfold_split_rejects_invalid_n_samples_eagerly(bad_n: object) -> None:
    cv = KFold(n_splits=3, shuffle=False)
    with pytest.raises(InvalidDataError):
        cv.split(bad_n)  # type: ignore[arg-type]
