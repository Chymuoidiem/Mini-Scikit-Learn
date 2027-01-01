"""TV3 · C12. Thử GaussianNB bằng ca tính tay, prior lệch, cột hằng và đổi tham số."""

import math
from statistics import NormalDist

import numpy as np
import pytest

from minisk.base import Classifier
from minisk.errors import InvalidDataError, NotFittedError
from minisk.naive_bayes import GaussianNB
from minisk.types import Array


@pytest.fixture
def two_groups() -> tuple[Array, Array]:
    """Lớp 2 gồm x = 0, 2 và lớp 8 gồm x = 8, 10."""
    return np.array([[0.0], [2.0], [8.0], [10.0]]), np.array([2.0, 2.0, 8.0, 8.0])


def test_statistics_match_hand_calculation(two_groups: tuple[Array, Array]) -> None:
    # Phương sai mỗi lớp là ((-1)^2 + 1^2) / 2 = 1, ddof=1 sẽ cho 2.
    # Phương sai cả cột là (25 + 9 + 9 + 25) / 4 = 17 nên phần làm trơn là 17e-9
    X, y = two_groups
    model = GaussianNB()

    assert model.fit(X, y) is model
    np.testing.assert_array_equal(model.classes_, [2.0, 8.0])
    np.testing.assert_array_equal(model.class_prior_, [0.5, 0.5])
    np.testing.assert_array_equal(model.theta_, [[1.0], [9.0]])
    np.testing.assert_allclose(model.var_, [[1 + 17e-9], [1 + 17e-9]], rtol=0, atol=1e-14)


def test_predict_matches_hand_calculation(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    model = GaussianNB().fit(X, y)
    query = np.array([[1.0], [9.0]])
    result = model.predict(query)

    assert result.shape == (2,)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [2.0, 8.0])
    # Tại tâm một lớp, điểm hai lớp chênh nhau 8^2 / 2 = 32
    scores = model._class_scores(query)
    np.testing.assert_allclose(scores[:, 0] - scores[:, 1], [32.0, -32.0], rtol=0, atol=1e-5)


def test_scores_match_normal_distribution() -> None:
    X = np.array([[0.0, 1.0], [2.0, 5.0], [1.0, 3.0], [8.0, 2.0], [10.0, 8.0]])
    y = np.array([2.0, 2.0, 2.0, 8.0, 8.0])
    model = GaussianNB().fit(X, y)
    query = np.array([[3.0, 4.0], [7.0, 0.5]])

    expected = [
        [
            math.log(prior)
            + sum(
                math.log(NormalDist(mean, math.sqrt(var)).pdf(value))
                for value, mean, var in zip(row, theta, variances, strict=True)
            )
            for prior, theta, variances in zip(
                model.class_prior_, model.theta_, model.var_, strict=True
            )
        ]
        for row in query
    ]
    # _class_scores bỏ phần chung của các lớp nên chỉ so độ chênh giữa hai lớp
    scores = model._class_scores(query)
    np.testing.assert_allclose(np.diff(scores), np.diff(expected), rtol=1e-12)


def test_unbalanced_prior_moves_boundary(two_groups: tuple[Array, Array]) -> None:
    # Prior bằng nhau thì ranh giới ở x = 5. Lặp lớp 8 ba lần giữ nguyên trung bình và phương sai
    # nhưng prior thành 1/4 và 3/4, ranh giới lùi về 5 - ln(3) / 8 = 4.863
    X, y = two_groups
    query = np.array([[4.9], [4.8]])

    np.testing.assert_array_equal(GaussianNB().fit(X, y).predict(query), [2.0, 2.0])

    rows = [0, 1, 2, 3, 2, 3, 2, 3]
    model = GaussianNB().fit(X[rows], y[rows])
    np.testing.assert_array_equal(model.class_prior_, [0.25, 0.75])
    np.testing.assert_array_equal(model.predict(query), [8.0, 2.0])


def test_prediction_uses_class_variance() -> None:
    # Lớp 2 có trung bình 5, phương sai 1. Lớp 8 có trung bình 10, phương sai 100.
    # Bỏ hằng số chung, tại x = 7 điểm là -2 và -2.35, tại x = 0 điểm là -12.5 và -2.80.
    # Quên log phương sai thì sai ở x = 7, chỉ xét tâm gần nhất thì sai ở x = 0
    X = np.array([[4.0], [6.0], [0.0], [20.0]])
    model = GaussianNB().fit(X, np.array([2.0, 2.0, 8.0, 8.0]))

    np.testing.assert_array_equal(model.predict(np.array([[7.0], [0.0]])), [2.0, 8.0])


def test_far_sample_does_not_underflow(two_groups: tuple[Array, Array]) -> None:
    # Mật độ của cả hai lớp tại x = 100 đều về 0 nếu không tính theo log
    X, y = two_groups
    np.testing.assert_array_equal(GaussianNB().fit(X, y).predict(np.array([[100.0]])), [8.0])


def test_unsorted_labels_match_score_columns() -> None:
    X = np.array([[20.0], [0.0], [10.0], [21.0], [1.0], [11.0]])
    model = GaussianNB().fit(X, np.array([5.0, 11.0, 2.0, 5.0, 11.0, 2.0]))

    np.testing.assert_array_equal(model.classes_, [2.0, 5.0, 11.0])
    np.testing.assert_array_equal(model.theta_, [[10.5], [20.5], [0.5]])
    np.testing.assert_array_equal(model.predict(np.array([[0.0], [10.0], [20.0]])), [11, 2, 5])


def test_class_with_one_sample() -> None:
    # Lớp 8 chỉ có một mẫu nên phương sai đúng bằng phần làm trơn, var([0, 2, 10]) = 56 / 3
    model = GaussianNB().fit(np.array([[0.0], [2.0], [10.0]]), np.array([2.0, 2.0, 8.0]))

    np.testing.assert_allclose(model.var_[1], [56e-9 / 3], rtol=1e-12)
    np.testing.assert_array_equal(model.predict(np.array([[1.0], [10.0]])), [2.0, 8.0])


def test_constant_column_keeps_prediction(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    model = GaussianNB().fit(np.column_stack((X, np.full(4, 7.0))), y)

    np.testing.assert_allclose(model.var_[:, 1], [17e-9, 17e-9], rtol=1e-12)
    np.testing.assert_array_equal(model.predict(np.array([[1.0, 7.0], [9.0, 7.0]])), [2.0, 8.0])


def test_all_constant_columns_use_prior() -> None:
    # 0.1 làm lộ sai số làm tròn của mean và var, 7.0 thì không
    X = np.full((10, 2), 0.1)
    y = np.repeat([2.0, 8.0], [3, 7])
    with np.errstate(all="raise"):
        model = GaussianNB().fit(X, y)
        result = model.predict(np.array([[0.1, 0.1], [5.0, -5.0]]))

    np.testing.assert_allclose(model.var_, np.full((2, 2), 1e-9), rtol=1e-12)
    np.testing.assert_array_equal(result, [8.0, 8.0])


# 1000000.1 làm lộ sai số làm tròn của mean (1 và 9 mẫu) và của var (7 và 8 mẫu)
@pytest.mark.parametrize(
    ("value", "counts"), [(0.0, [1, 3]), (1000000.1, [1, 9]), (1000000.1, [7, 8])]
)
def test_far_sample_keeps_prior_when_columns_are_constant(value: float, counts: list[int]) -> None:
    # Khi học toàn số 0, log mật độ tại x = 10000 cỡ -5e16. Cộng thẳng log prior vào thì
    # hai lớp hòa và ra nhãn 2, đúng ra độ chênh điểm phải còn nguyên log của tỉ số hai prior
    y = np.repeat([2.0, 8.0], counts)
    model = GaussianNB().fit(np.full((len(y), 1), value), y)
    query = np.array([[10000.0], [-1e9]])

    gap = math.log(counts[1] / counts[0])
    np.testing.assert_array_equal(model.predict(query), [8.0, 8.0])
    np.testing.assert_allclose(np.diff(model._class_scores(query)), [[gap], [gap]], rtol=1e-12)


def test_far_constant_column_keeps_other_columns(two_groups: tuple[Array, Array]) -> None:
    # Cột thứ hai luôn bằng 7 khi học nên không phân biệt được lớp, dù mẫu mới có giá trị rất xa
    X, y = two_groups
    model = GaussianNB().fit(np.column_stack((X, np.full(4, 7.0))), y)

    np.testing.assert_array_equal(model.predict(np.array([[1.0, 1e6], [9.0, 1e6]])), [2.0, 8.0])


def test_predict_rejects_sample_outside_float64(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    model = GaussianNB().fit(X, y)

    with np.errstate(over="ignore"), pytest.raises(InvalidDataError, match="quá xa"):
        model.predict(np.array([[1e200]]))


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_fit_rejects_variance_outside_float64(
    two_groups: tuple[Array, Array], scale: float
) -> None:
    X, y = two_groups
    model = GaussianNB()

    with np.errstate(all="ignore"), pytest.raises(InvalidDataError, match="chuẩn hóa"):
        model.fit(X * scale, y)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_uses_predict_from_classifier() -> None:
    assert GaussianNB.predict is Classifier.predict


def test_model_does_not_share_or_change_input(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    X_before, y_before = X.copy(), y.copy()
    model = GaussianNB().fit(X, y)
    model.predict(X)
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)

    X[:] = 100.0
    y[:] = 2.0
    np.testing.assert_array_equal(model.predict(np.array([[1.0], [9.0]])), [2.0, 8.0])


def test_refit_replaces_previous_classes(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    model = GaussianNB().fit(X, y)

    model.fit(np.array([[0.0, 0.0], [9.0, 9.0], [5.0, 5.0]]), np.array([4.0, 3.0, 1.0]))

    np.testing.assert_array_equal(model.classes_, [1.0, 3.0, 4.0])
    assert model.class_prior_.shape == (3,)
    assert model.theta_.shape == model.var_.shape == (3, 2)
    np.testing.assert_array_equal(model.predict(np.array([[0.0, 0.0]])), [4.0])


def test_failed_refit_blocks_predict(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    model = GaussianNB().fit(X, y)

    with pytest.raises(InvalidDataError):
        model.fit(X, y[:2])
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_predict_checks_state_and_columns(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    model = GaussianNB()

    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(InvalidDataError, match="2 cột.*1 cột"):
        model.fit(X, y).predict(np.ones((3, 2)))


def test_changing_var_smoothing_requires_refit(two_groups: tuple[Array, Array]) -> None:
    X, y = two_groups
    model = GaussianNB().fit(X, y)

    model.set_params(var_smoothing=1e-9)
    np.testing.assert_array_equal(model.predict(X), y)

    model.set_params(var_smoothing=1)
    with pytest.raises(NotFittedError):
        model.predict(X)
    np.testing.assert_allclose(model.fit(X, y).var_, [[18.0], [18.0]], rtol=1e-12)


@pytest.mark.parametrize("value", [0, -1e-9, math.inf, math.nan, True, "1e-9", None])
def test_rejects_invalid_var_smoothing(value: object) -> None:
    with pytest.raises(InvalidDataError, match="var_smoothing"):
        GaussianNB(var_smoothing=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "params",
    [{"var_smoothing": -1.0}, {"priors": None}, {"var_smoothing": 1e-6, "priors": None}],
)
def test_rejected_params_keep_model_unchanged(
    two_groups: tuple[Array, Array], params: dict[str, object]
) -> None:
    X, y = two_groups
    model = GaussianNB().fit(X, y)

    with pytest.raises(ValueError, match="var_smoothing|priors"):
        model.set_params(**params)

    assert model.get_params() == {"var_smoothing": 1e-9}
    np.testing.assert_array_equal(model.predict(X), y)


def test_params_and_repr() -> None:
    model = GaussianNB()
    model.get_params()["var_smoothing"] = 1.0

    assert model.var_smoothing == 1e-9
    assert repr(model) == "GaussianNB(var_smoothing=1e-09)"
