"""TV2 · B11. Kiểm tra đọc bộ dữ liệu hồi quy và Iris từ tệp CSV cục bộ."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from minisk.datasets import load_iris, load_regression
from minisk.types import Array


def test_load_regression_matches_six_sample_fixture(
    regression_data: tuple[Array, Array],
) -> None:
    expected_X, expected_y = regression_data
    X, y = load_regression()

    assert X.dtype == np.float64
    assert y.dtype == np.float64
    assert X.shape == (6, 2)
    assert y.shape == (6,)
    np.testing.assert_array_equal(X, expected_X)
    np.testing.assert_array_equal(y, expected_y)


def test_load_iris_shape_classes_and_separation() -> None:
    X, labels = load_iris()

    assert X.dtype == np.float64
    assert X.shape == (150, 4)
    assert len(labels) == 150
    assert Counter(labels) == {
        "Iris-setosa": 50,
        "Iris-versicolor": 50,
        "Iris-virginica": 50,
    }
    assert set(labels[:50]) == {"Iris-setosa"}
    assert set(labels[50:100]) == {"Iris-versicolor"}
    assert set(labels[100:]) == {"Iris-virginica"}
    np.testing.assert_allclose(X[0], [5.1, 3.5, 1.4, 0.2])
    np.testing.assert_allclose(X[-1], [5.9, 3.0, 5.1, 1.8])
    np.testing.assert_allclose(X.sum(axis=0), [876.5, 458.1, 563.8, 179.8])
    assert np.all(np.isfinite(X))


def test_load_iris_rejects_missing_column(tmp_path: Path) -> None:
    bad_file = tmp_path / "iris_missing.csv"
    bad_file.write_text(
        "sepal_length,sepal_width,petal_length,species\n5.1,3.5,1.4,Iris-setosa\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Thiếu cột"):
        load_iris(bad_file)


def test_load_regression_rejects_missing_column(tmp_path: Path) -> None:
    bad_file = tmp_path / "reg_missing.csv"
    bad_file.write_text("x,y\n0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Thiếu cột"):
        load_regression(bad_file)


def test_load_iris_rejects_blank_label(tmp_path: Path) -> None:
    bad_file = tmp_path / "iris_blank_label.csv"
    bad_file.write_text(
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "5.1,3.5,1.4,0.2,   \n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Nhãn lớp rỗng"):
        load_iris(bad_file)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "sepal_length,sepal_width,petal_length,petal_width,species\n",
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "abc,3.5,1.4,0.2,Iris-setosa\n",
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "nan,3.5,1.4,0.2,Iris-setosa\n",
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "5.1,3.5,1.4\n",
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "5.1,3.5,1.4,0.2,Iris-setosa,extra\n",
    ],
)
def test_load_iris_rejects_malformed_csv(tmp_path: Path, content: str) -> None:
    bad_file = tmp_path / "iris_bad.csv"
    bad_file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_iris(bad_file)


def test_loaders_reject_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Không tìm thấy"):
        load_iris(tmp_path / "no_iris.csv")
    with pytest.raises(FileNotFoundError, match="Không tìm thấy"):
        load_regression(tmp_path / "no_reg.csv")


def test_loaders_accept_custom_paths(tmp_path: Path) -> None:
    reg_file = tmp_path / "custom_reg.csv"
    reg_file.write_text("x,constant,y\n1,7,3\n2,7,5\n", encoding="utf-8")
    X_reg, y_reg = load_regression(reg_file)
    assert X_reg.shape == (2, 2)
    assert y_reg.shape == (2,)

    iris_file = tmp_path / "custom_iris.csv"
    iris_file.write_text(
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "5.1,3.5,1.4,0.2,Iris-setosa\n",
        encoding="utf-8",
    )
    X_iris, labels = load_iris(iris_file)
    assert X_iris.shape == (1, 4)
    assert labels == ["Iris-setosa"]
