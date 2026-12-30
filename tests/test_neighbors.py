"""TV3 · C11. Thử kNN bằng ca tính tay, hòa phiếu, hòa khoảng cách và đổi tham số."""

import numpy as np
import pytest
from numpy.typing import NDArray

from minisk.base import Classifier
from minisk.errors import InvalidDataError, NotFittedError
from minisk.neighbors import KNeighborsClassifier
from minisk.types import Array

type ClassificationData = tuple[Array, Array, NDArray[np.intp]]


# Tại x = 4, khoảng cách tới [0, 2, 5, 9] là [4, 2, 1, 5] nên thứ tự gần dần là 5, 2, 0, 9
# và nhãn tương ứng là 8, 2, 2, 8. k = 2 và k = 4 hòa phiếu nên chọn nhãn nhỏ hơn là 2.
@pytest.mark.parametrize(
    ("k", "votes", "label"),
    [(1, [0, 1], 8.0), (2, [1, 1], 2.0), (3, [2, 1], 2.0), (4, [2, 2], 2.0)],
)
def test_votes_match_hand_calculation(
    classification_data: ClassificationData, k: int, votes: list[int], label: float
) -> None:
    X, y, _ = classification_data
    model = KNeighborsClassifier(n_neighbors=k)
    query = np.array([[4.0]])

    assert model.fit(X, y) is model
    np.testing.assert_array_equal(model.classes_, [2.0, 8.0])
    np.testing.assert_array_equal(model._class_scores(query), [votes])
    np.testing.assert_array_equal(model.predict(query), [label])


def test_predict_returns_one_label_per_row(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    result = KNeighborsClassifier(n_neighbors=1).fit(X, y).predict(np.array([[8.0], [1.0], [4.0]]))

    assert result.shape == (3,)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [8.0, 2.0, 8.0])


def test_equal_distances_prefer_earlier_training_row() -> None:
    # x = 1 cách đều 0 và 2, đảo thứ tự hàng thì nhãn đổi theo hàng đứng trước
    X = np.array([[0.0], [2.0]])
    y = np.array([8.0, 2.0])
    query = np.array([[1.0]])

    model = KNeighborsClassifier(n_neighbors=1)
    np.testing.assert_array_equal(model.fit(X, y).predict(query), [8.0])
    np.testing.assert_array_equal(model.fit(X[::-1], y[::-1]).predict(query), [2.0])


def test_equal_distances_keep_order_on_many_rows() -> None:
    # Hàng lẻ có x = 0 nên cách đều gốc, mười hàng lẻ đầu tiên (1 đến 19) mang nhãn 8.
    # Mảng hai hàng quá ngắn để lộ lỗi khi argsort không dùng kind="stable"
    X = np.tile([[5.0], [0.0]], (50, 1))
    y = np.repeat([8.0, 2.0], [20, 80])
    model = KNeighborsClassifier(n_neighbors=10).fit(X, y)

    np.testing.assert_array_equal(model._class_scores(np.array([[0.0]])), [[0, 10]])


def test_uses_euclidean_distance() -> None:
    # Từ gốc, (3, 3) cách sqrt(18) = 4.24 còn (0, 5) cách 5. Khoảng cách Manhattan là 6 và 5
    X = np.array([[3.0, 3.0], [0.0, 5.0]])
    model = KNeighborsClassifier(n_neighbors=1).fit(X, np.array([2.0, 8.0]))

    np.testing.assert_array_equal(model.predict(np.array([[0.0, 0.0]])), [2.0])


def test_three_way_tie_picks_smallest_label() -> None:
    # Mỗi nhãn một phiếu, nhãn của hàng gần nhất là 11 nhưng kết quả vẫn là 2
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    model = KNeighborsClassifier(n_neighbors=3).fit(X, np.array([11.0, 2.0, 5.0, 5.0]))
    query = np.array([[0.0]])

    np.testing.assert_array_equal(model.classes_, [2.0, 5.0, 11.0])
    np.testing.assert_array_equal(model._class_scores(query), [[1, 1, 1]])
    np.testing.assert_array_equal(model.predict(query), [2.0])


def test_uses_predict_from_classifier() -> None:
    assert KNeighborsClassifier.predict is Classifier.predict


def test_fit_rejects_k_larger_than_sample_count(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    model = KNeighborsClassifier(n_neighbors=5)

    with pytest.raises(InvalidDataError, match="n_neighbors=5.*4"):
        model.fit(X, y)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_fit_copies_training_data(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    model = KNeighborsClassifier(n_neighbors=1).fit(X, y)

    X[:] = 100.0
    y[:] = 2.0

    np.testing.assert_array_equal(model.predict(np.array([[4.0]])), [8.0])


def test_predict_does_not_change_input(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    query = np.array([[4.0], [1.0]])
    KNeighborsClassifier(n_neighbors=3).fit(X, y).predict(query)

    np.testing.assert_array_equal(query, [[4.0], [1.0]])


def test_refit_replaces_previous_data(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    model = KNeighborsClassifier(n_neighbors=1).fit(X, y)

    model.fit(np.array([[0.0, 0.0], [9.0, 9.0]]), np.array([5.0, 3.0]))

    np.testing.assert_array_equal(model.classes_, [3.0, 5.0])
    np.testing.assert_array_equal(model.predict(np.array([[1.0, 1.0]])), [5.0])


def test_failed_refit_blocks_predict(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    model = KNeighborsClassifier(n_neighbors=3).fit(X, y)

    with pytest.raises(InvalidDataError):
        model.fit(X[:2], y[:2])
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_predict_checks_state_and_columns(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    model = KNeighborsClassifier(n_neighbors=1)

    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(InvalidDataError, match="2 cột.*1 cột"):
        model.fit(X, y).predict(np.ones((3, 2)))


def test_changing_k_requires_refit(classification_data: ClassificationData) -> None:
    X, y, _ = classification_data
    query = np.array([[4.0]])
    model = KNeighborsClassifier(n_neighbors=1).fit(X, y)

    model.set_params(n_neighbors=1)
    np.testing.assert_array_equal(model.predict(query), [8.0])

    model.set_params(n_neighbors=3)
    with pytest.raises(NotFittedError):
        model.predict(query)
    np.testing.assert_array_equal(model.fit(X, y).predict(query), [2.0])


@pytest.mark.parametrize("value", [0, -1, True, 3.0, "3", None])
def test_rejects_invalid_n_neighbors(value: object) -> None:
    with pytest.raises(InvalidDataError, match="n_neighbors"):
        KNeighborsClassifier(n_neighbors=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "params",
    [{"n_neighbors": 0}, {"n_neighbors": True}, {"p": 2}, {"n_neighbors": 3, "p": 2}],
)
def test_rejected_params_keep_model_unchanged(
    classification_data: ClassificationData, params: dict[str, object]
) -> None:
    X, y, _ = classification_data
    model = KNeighborsClassifier(n_neighbors=1).fit(X, y)

    with pytest.raises(ValueError, match="n_neighbors|p"):
        model.set_params(**params)

    assert model.get_params() == {"n_neighbors": 1}
    np.testing.assert_array_equal(model.predict(np.array([[4.0]])), [8.0])


def test_params_and_repr() -> None:
    model = KNeighborsClassifier()
    model.get_params()["n_neighbors"] = 1

    assert model.n_neighbors == 5
    assert repr(model) == "KNeighborsClassifier(n_neighbors=5)"
