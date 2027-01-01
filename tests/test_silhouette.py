"""TV3 · C14. Kiểm tra silhouette_score bằng ca tính tay và các trường hợp không xác định."""

import numpy as np
import pytest

from minisk.cluster import KMeans
from minisk.errors import InvalidDataError
from minisk.metrics import silhouette_score

X_LINE = np.array([[0.0], [2.0], [8.0], [10.0]])


def test_four_points_match_hand_calculation() -> None:
    # Điểm 0 và 10: a = 2, b = 9, s = 7/9. Điểm 2 và 8: a = 2, b = 7, s = 5/7
    result = silhouette_score(X_LINE, np.array([0.0, 0.0, 1.0, 1.0]))
    assert result == pytest.approx(47 / 63)
    assert type(result) is float


def test_distance_uses_all_columns() -> None:
    # Hai cặp điểm cách nhau 5 theo tam giác 3-4-5, cạnh còn lại 12 và đường chéo 13
    X = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 12.0], [3.0, 4.0, 12.0]])
    # Mọi điểm: a = 5, b = (12 + 13) / 2 = 12.5, s = 0.6
    assert silhouette_score(X, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.6)


def test_uses_nearest_other_cluster() -> None:
    # Điểm đơn 1 và 100 nhận 0. Với hai điểm ở giữa, a = 1, b lấy theo cụm gần hơn là 3 và 4
    X = np.array([[1.0], [4.0], [5.0], [100.0]])
    labels = np.array([0.0, 1.0, 1.0, 2.0])
    assert silhouette_score(X, labels) == pytest.approx((2 / 3 + 3 / 4) / 4)


def test_wrong_clusters_get_negative_score() -> None:
    # Ghép 0 với 8 và 2 với 10. Điểm 0 và 10: a = 8, b = 6, s = -1/4. Điểm 2 và 8: a = 8, b = 4
    result = silhouette_score(X_LINE, np.array([0.0, 1.0, 0.0, 1.0]))
    assert result == pytest.approx((-1 / 4 - 1 / 2) / 2)


@pytest.mark.parametrize(
    "labels", [[1.0, 1.0, 0.0, 0.0], [5.0, 5.0, 2.0, 2.0], [-1.0, -1.0, 7.5, 7.5]]
)
def test_renaming_clusters_keeps_score(labels: list[float]) -> None:
    assert silhouette_score(X_LINE, np.array(labels)) == pytest.approx(47 / 63)


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e307])
def test_scaling_data_keeps_score(scale: float) -> None:
    result = silhouette_score(X_LINE * scale, np.array([0.0, 0.0, 1.0, 1.0]))
    assert result == pytest.approx(47 / 63)


def test_opposite_ends_of_float64_range() -> None:
    # Hiệu của hai đầu là 2e308, vượt float64 nếu không thu nhỏ trước
    X = np.array([[-1e308], [-1e308], [1e308], [1e308]])
    assert silhouette_score(X, np.array([0.0, 0.0, 1.0, 1.0])) == 1.0


def test_large_constant_column_keeps_score() -> None:
    X = np.column_stack((X_LINE, np.full(4, 1e200)))
    assert silhouette_score(X, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(47 / 63)


def test_row_order_does_not_change_score() -> None:
    order = [2, 0, 3, 1]
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    assert silhouette_score(X_LINE[order], labels[order]) == pytest.approx(47 / 63)


def test_single_point_cluster_counts_as_zero() -> None:
    # Điểm 0: a = 2, b = 10, s = 4/5. Điểm 2: a = 2, b = 8, s = 3/4. Điểm 10 đứng một mình, s = 0
    X = np.array([[0.0], [2.0], [10.0]])
    # errstate biến cảnh báo chia 0 của NumPy thành lỗi
    with np.errstate(all="raise"):
        result = silhouette_score(X, np.array([0.0, 0.0, 1.0]))
    assert result == pytest.approx((4 / 5 + 3 / 4) / 3)


def test_identical_points_score_zero() -> None:
    # a = b = 0 với mọi điểm, không được chia cho 0
    with np.errstate(all="raise"):
        result = silhouette_score(np.full((4, 2), 3.0), np.array([0.0, 0.0, 1.0, 1.0]))
    assert result == 0.0


@pytest.mark.parametrize(
    "labels", [[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0]], ids=["một cụm", "n cụm"]
)
def test_rejects_undefined_number_of_clusters(labels: list[float]) -> None:
    with pytest.raises(InvalidDataError, match="Số cụm phải từ 2 đến 3"):
        silhouette_score(X_LINE, np.array(labels))


@pytest.mark.parametrize(
    ("X", "labels", "message"),
    [
        ([0.0, 2.0, 8.0], [0.0, 0.0, 1.0], "2D"),
        ([[0.0], [np.nan], [8.0]], [0.0, 0.0, 1.0], "NaN"),
        ([[0.0], [2.0], [8.0]], [0.0, 1.0], "1D"),
        ([[0.0], [2.0], [8.0]], [[0.0], [0.0], [1.0]], "1D"),
        ([[0.0], [2.0], [8.0]], [0.0, 0.0, np.nan], "hữu hạn"),
        ([[0.0], [2.0], [8.0]], ["a", "a", "b"], "số thực"),
        ([[0.0], [2.0], [8.0]], [True, True, False], "số thực"),
    ],
)
def test_rejects_invalid_input(X: list[object], labels: list[object], message: str) -> None:
    with pytest.raises(InvalidDataError, match=message):
        silhouette_score(np.array(X), np.array(labels))


def test_inputs_stay_unchanged() -> None:
    X = X_LINE.copy()
    labels = np.array([5.0, 5.0, 2.0, 2.0])
    silhouette_score(X, labels)
    np.testing.assert_array_equal(X, X_LINE)
    np.testing.assert_array_equal(labels, [5.0, 5.0, 2.0, 2.0])


def test_accepts_labels_from_kmeans() -> None:
    model = KMeans(n_clusters=2).fit(X_LINE)
    assert silhouette_score(X_LINE, model.predict(X_LINE)) == pytest.approx(47 / 63)
