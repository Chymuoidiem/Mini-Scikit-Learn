"""TV3 · C04 đến C06. Thử hồi quy, dự đoán trước fit và thay đổi fit_intercept."""

import numpy as np
import pytest

from minisk.linear import LinearRegression
from minisk.types import Array


def test_fit_learns_line() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, 3.0, 5.0])
    model = LinearRegression()

    assert model.fit(X, y) is model
    np.testing.assert_allclose(model.coef_, [2.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.intercept_, 1.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.predict(np.array([[4.0]])), [9.0], rtol=0, atol=1e-8)


def test_fit_handles_constant_column(regression_data: tuple[Array, Array]) -> None:
    # Cột hằng 7 thành 0 sau khi trừ trung bình nên ma trận thiếu hạng
    X, y = regression_data
    model = LinearRegression().fit(X[:4], y[:4])

    np.testing.assert_allclose(model.coef_, [2.0, 0.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.predict(X[4:]), [9.0, 11.0], rtol=0, atol=1e-8)


def test_fit_handles_duplicate_columns() -> None:
    # Hai cột giống nhau có vô số nghiệm, lstsq chọn nghiệm có chuẩn nhỏ nhất
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y = np.array([1.0, 3.0, 5.0])
    model = LinearRegression().fit(X, y)

    np.testing.assert_allclose(model.coef_, [1.0, 1.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.predict(X), y, rtol=0, atol=1e-8)


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        LinearRegression().predict(np.array([[4.0]]))


def test_predict_requires_refit_after_param_change() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, 3.0, 5.0])
    model = LinearRegression().fit(X, y)

    model.set_params(fit_intercept=False)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(np.array([[4.0]]))

    # Đường qua gốc có hệ số (0*1 + 1*3 + 2*5) / (0 + 1 + 4) = 2.6 nên dự đoán 10.4, không còn 9
    model.fit(X, y)
    np.testing.assert_allclose(model.predict(np.array([[4.0]])), [10.4], rtol=0, atol=1e-8)


@pytest.mark.parametrize("n_columns", [1, 3])
def test_predict_rejects_wrong_column_count(
    regression_data: tuple[Array, Array], n_columns: int
) -> None:
    X, y = regression_data
    model = LinearRegression().fit(X, y)

    # NumPy cũng báo ValueError khi nhân lệch cột nên phải so cả nội dung lỗi
    with pytest.raises(ValueError, match=f"{n_columns} cột.*2 cột"):
        model.predict(np.ones((2, n_columns)))


def test_predict_rejects_1d_input() -> None:
    model = LinearRegression().fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))

    with pytest.raises(ValueError, match="2D"):
        model.predict(np.array([4.0]))


def test_refit_replaces_previous_result() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    model = LinearRegression().fit(X, np.array([1.0, 3.0, 5.0]))

    # y = 4 - x
    model.fit(X, np.array([4.0, 3.0, 2.0]))
    np.testing.assert_allclose(model.coef_, [-1.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.intercept_, 4.0, rtol=0, atol=1e-8)

    y_pred = model.predict(X)
    assert y_pred.shape == (3,)
    np.testing.assert_allclose(y_pred, [4.0, 3.0, 2.0], rtol=0, atol=1e-8)


def test_params_follow_base_class() -> None:
    model = LinearRegression()
    assert model.get_params() == {"fit_intercept": True}

    assert model.set_params(fit_intercept=False) is model
    assert model.fit_intercept is False
    assert model.get_params() == {"fit_intercept": False}


def test_fit_intercept_rejects_non_bool() -> None:
    with pytest.raises(ValueError, match="bool"):
        LinearRegression(fit_intercept=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        LinearRegression().set_params(fit_intercept=1)


def test_coefficients_on_scaled_data(regression_data: tuple[Array, Array]) -> None:
    # Chuẩn hóa bằng tay theo docs/data.md: trung bình [1.5, 7], hệ số chia [sqrt(1.25), 1]
    X, y = regression_data
    X_scaled = (X - [1.5, 7.0]) / [np.sqrt(1.25), 1.0]
    model = LinearRegression().fit(X_scaled[:4], y[:4])

    np.testing.assert_allclose(model.coef_, [np.sqrt(5.0), 0.0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model.intercept_, 4.0, rtol=0, atol=1e-8)


# y = 2x cho hệ số 2 dù có học hệ số chặn hay không, y = 2x + 1 mới phân biệt được hai trường hợp
@pytest.mark.parametrize(("y", "slope"), [([0.0, 2.0, 4.0], 2.0), ([1.0, 3.0, 5.0], 2.6)])
def test_fit_without_intercept(y: list[float], slope: float) -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    model = LinearRegression(fit_intercept=False).fit(X, np.array(y))

    np.testing.assert_allclose(model.coef_, [slope], rtol=0, atol=1e-8)
    assert model.intercept_ == 0.0


@pytest.mark.parametrize(
    "params",
    [{"fit_intercept": 1}, {"alpha": 0.1}, {"fit_intercept": False, "alpha": 0.1}],
)
def test_rejected_params_keep_model_unchanged(params: dict[str, object]) -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, 3.0, 5.0])
    model = LinearRegression().fit(X, y)

    with pytest.raises(ValueError, match="bool|alpha"):
        model.set_params(**params)

    assert model.fit_intercept is True
    assert model.get_params() == {"fit_intercept": True}
    np.testing.assert_allclose(model.predict(X), y, rtol=0, atol=1e-8)


def test_editing_get_params_copy_keeps_model_unchanged() -> None:
    model = LinearRegression()
    model.get_params()["fit_intercept"] = False

    assert model.fit_intercept is True


def test_score_mse_matches_hand_calculation() -> None:
    X = np.array([[0.0], [1.0]])
    model = LinearRegression().fit(X, np.array([1.0, 3.0]))

    assert model.score_mse(X, np.array([1.0, 3.0])) == pytest.approx(0.0, abs=1e-10)
    # Dự đoán [1, 3], đích [2, 1]: ((1 - 2)^2 + (3 - 1)^2) / 2 = 2.5
    assert model.score_mse(X, np.array([2.0, 1.0])) == pytest.approx(2.5)
