"""TV2 · B14. Kiểm tra thuật toán phân cụm KMeans, tham số và các ca biên."""

import numpy as np
import pytest

from minisk.base import Predictor
from minisk.cluster import KMeans
from minisk.errors import InvalidDataError, NotFittedError


def _same_cluster_matrix(labels: np.ndarray) -> np.ndarray:
    return np.asarray(labels[:, np.newaxis] == labels[np.newaxis, :], dtype=bool)


def test_kmeans_defaults_and_four_points_hand_calculation() -> None:
    model = KMeans()
    assert model.n_clusters == 3
    assert model.max_iter == 100
    assert model.seed == 42
    assert repr(model) == "KMeans(n_clusters=3, max_iter=100, seed=42)"

    X = np.array([[0.0], [2.0], [8.0], [10.0]])
    kmeans = KMeans(n_clusters=2, seed=42)
    predictor: Predictor = kmeans
    fitted = predictor.fit(X, np.zeros(4))
    assert fitted is kmeans
    assert kmeans.n_features_in_ == 1

    centers_sorted = np.sort(kmeans.cluster_centers_[:, 0])
    np.testing.assert_allclose(centers_sorted, [1.0, 9.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(kmeans.inertia_, 4.0, rtol=0.0, atol=1e-12)

    assert kmeans.labels_.dtype == np.float64
    assert kmeans.labels_.shape == (4,)
    assert kmeans.labels_[0] == kmeans.labels_[1]
    assert kmeans.labels_[2] == kmeans.labels_[3]
    assert kmeans.labels_[0] != kmeans.labels_[2]

    preds = kmeans.predict(X)
    assert preds.dtype == np.float64
    np.testing.assert_array_equal(preds, kmeans.labels_)

    new_preds = kmeans.predict([[0.5], [9.5]])
    assert new_preds[0] == kmeans.labels_[0]
    assert new_preds[1] == kmeans.labels_[2]


def test_kmeans_does_not_stop_early_on_tiny_values() -> None:
    X = np.array([[0.0], [2e-13], [8e-13], [10e-13]])
    # Seed 0 chọn hai tâm cuối nên điểm 8e-13 phải đổi cụm sau vòng đầu.
    model = KMeans(n_clusters=2, seed=0).fit(X)

    centers = np.sort(model.cluster_centers_[:, 0])
    np.testing.assert_allclose(centers, [1e-13, 9e-13], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(model.inertia_, 4e-26, rtol=1e-12, atol=0.0)


def test_kmeans_ignores_y_and_partition_is_invariant_to_label_relabeling() -> None:
    X = np.array([[0.0], [2.0], [8.0], [10.0]])
    fit_none = KMeans(n_clusters=2, seed=42).fit(X)
    fit_y1 = KMeans(n_clusters=2, seed=42).fit(X, [0.0, 1.0, 2.0, 3.0])
    fit_y2 = KMeans(n_clusters=2, seed=42).fit(X, [9.0, 7.0, 5.0, 1.0])

    np.testing.assert_array_equal(fit_none.cluster_centers_, fit_y1.cluster_centers_)
    np.testing.assert_array_equal(fit_none.cluster_centers_, fit_y2.cluster_centers_)
    np.testing.assert_array_equal(fit_none.labels_, fit_y1.labels_)
    np.testing.assert_array_equal(fit_none.labels_, fit_y2.labels_)
    assert fit_none.inertia_ == fit_y1.inertia_ == fit_y2.inertia_

    original_labels = fit_none.predict(X)
    fit_none.cluster_centers_ = fit_none.cluster_centers_[::-1].copy()
    reordered_labels = fit_none.predict(X)

    np.testing.assert_array_equal(reordered_labels, 1.0 - original_labels)
    np.testing.assert_array_equal(
        _same_cluster_matrix(original_labels),
        _same_cluster_matrix(reordered_labels),
    )


def test_kmeans_same_seed_reproducible_and_keeps_copy_of_input() -> None:
    X = np.array([[0.0, 1.0], [0.5, 1.5], [10.0, 11.0], [10.5, 11.5]])
    original = X.copy()
    first = KMeans(n_clusters=2, seed=7).fit(X)
    second = KMeans(n_clusters=2, seed=7).fit(original)

    X[0, 0] = 999.0
    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)
    assert first.inertia_ == second.inertia_
    assert np.all(np.isfinite(first.cluster_centers_))


def test_kmeans_handles_duplicate_samples_and_empty_cluster() -> None:
    same_points = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    model = KMeans(n_clusters=2, seed=42).fit(same_points)

    assert np.all(np.isfinite(model.cluster_centers_))
    np.testing.assert_array_equal(model.cluster_centers_, [[1.0, 2.0], [1.0, 2.0]])
    np.testing.assert_array_equal(model.labels_, [0.0, 0.0, 0.0])
    assert model.inertia_ == 0.0

    mixed_dups = np.array([[0.0], [0.0], [10.0], [10.0]])
    dup_model = KMeans(n_clusters=2, seed=42).fit(mixed_dups)
    assert np.all(np.isfinite(dup_model.cluster_centers_))
    assert np.isfinite(dup_model.inertia_)

    exact_k = KMeans(n_clusters=4, seed=42).fit([[0.0], [2.0], [8.0], [10.0]])
    assert exact_k.inertia_ == 0.0


def test_kmeans_max_iter_recomputes_labels_and_inertia_from_final_centers() -> None:
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [100.0]])
    model = KMeans(n_clusters=3, max_iter=1, seed=0).fit(X)

    diff = X[:, np.newaxis, :] - model.cluster_centers_[np.newaxis, :, :]
    sq_dist = np.sum(diff * diff, axis=2)
    expected_labels = np.argmin(sq_dist, axis=1).astype(np.float64)
    expected_inertia = float(np.sum(sq_dist[np.arange(X.shape[0]), expected_labels.astype(int)]))

    assert np.all(np.isfinite(model.cluster_centers_))
    np.testing.assert_array_equal(model.labels_, expected_labels)
    np.testing.assert_allclose(model.inertia_, expected_inertia, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(X), expected_labels)


@pytest.mark.parametrize(
    ("param", "bad_value"),
    [
        ("n_clusters", 0),
        ("n_clusters", -1),
        ("n_clusters", True),
        ("n_clusters", False),
        ("n_clusters", 1.5),
        ("n_clusters", "2"),
        ("max_iter", 0),
        ("max_iter", -5),
        ("max_iter", True),
        ("max_iter", 1.5),
        ("seed", -1),
        ("seed", True),
        ("seed", False),
        ("seed", 1.5),
    ],
)
def test_kmeans_rejects_invalid_params(param: str, bad_value: object) -> None:
    with pytest.raises(InvalidDataError):
        KMeans(**{param: bad_value})  # type: ignore[arg-type]

    model = KMeans(n_clusters=2, seed=42)
    with pytest.raises(InvalidDataError):
        model.set_params(**{param: bad_value})


def test_kmeans_params_copy_atomic_update_and_refit_lifecycle() -> None:
    X = np.array([[0.0], [2.0], [8.0], [10.0]])
    model = KMeans(n_clusters=2, max_iter=100, seed=42).fit(X)
    original_preds = model.predict(X)

    params = model.get_params()
    params["n_clusters"] = 99
    assert model.n_clusters == 2

    with pytest.raises(ValueError, match="unknown"):
        model.set_params(n_clusters=3, unknown=1)
    assert model.n_clusters == 2
    np.testing.assert_array_equal(model.predict(X), original_preds)

    with pytest.raises(InvalidDataError):
        model.set_params(n_clusters=3, seed=True)
    assert model.n_clusters == 2
    assert model.seed == 42
    np.testing.assert_array_equal(model.predict(X), original_preds)

    assert model.set_params(n_clusters=2, max_iter=100, seed=42) is model
    np.testing.assert_array_equal(model.predict(X), original_preds)

    model.set_params(n_clusters=3)
    with pytest.raises(NotFittedError):
        model.predict(X)

    X_2d = np.array([[0.0, 0.0], [1.0, 1.0], [10.0, 10.0], [11.0, 11.0]])
    model.fit(X_2d)
    assert model.n_features_in_ == 2
    assert model.cluster_centers_.shape == (3, 2)


def test_kmeans_validation_errors_and_failed_fit_blocks_predict() -> None:
    model = KMeans(n_clusters=2, seed=42)
    X = np.array([[0.0], [2.0], [8.0], [10.0]])

    with pytest.raises(NotFittedError):
        model.predict(X)

    with pytest.raises(InvalidDataError, match="lớn hơn số mẫu học"):
        KMeans(n_clusters=5, seed=42).fit(X)

    model.fit(X)
    with pytest.raises(InvalidDataError, match="2 cột.*1 cột"):
        model.predict([[0.0, 1.0]])
    with pytest.raises(InvalidDataError, match="2D"):
        model.predict([0.0, 2.0])
    with pytest.raises(InvalidDataError, match="NaN"):
        model.predict([[np.nan]])

    with pytest.raises(InvalidDataError):
        model.fit([[np.inf]])
    with pytest.raises(NotFittedError):
        model.predict(X)

    model.fit(X)
    assert model.predict(X).shape == (4,)
