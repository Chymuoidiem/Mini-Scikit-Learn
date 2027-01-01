"""TV1 · A15. Kiểm tra cùng một hợp đồng tham số trên bốn mô hình thật."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from minisk.base import Estimator
from minisk.cluster import KMeans
from minisk.errors import InvalidDataError, NotFittedError
from minisk.linear import LinearRegression
from minisk.naive_bayes import GaussianNB
from minisk.neighbors import KNeighborsClassifier


@pytest.mark.parametrize(
    ("build", "key", "new_value", "bad_value"),
    [
        pytest.param(LinearRegression, "fit_intercept", False, 1, id="linear"),
        pytest.param(
            partial(KNeighborsClassifier, n_neighbors=1), "n_neighbors", 3, 0, id="knn"
        ),
        pytest.param(GaussianNB, "var_smoothing", 1e-6, -1.0, id="gaussian-nb"),
        pytest.param(partial(KMeans, n_clusters=2), "n_clusters", 3, 0, id="kmeans"),
    ],
)
def test_parameter_contract(
    build: Callable[[], Estimator], key: str, new_value: object, bad_value: object
) -> None:
    X = np.array([[0.0], [2.0], [8.0], [10.0]])
    y = np.array([2.0, 2.0, 8.0, 8.0])
    model = build().fit(X, y)
    before = model.predict(X).copy()
    original = model.get_params()

    copy = model.get_params()
    copy[key] = new_value
    assert model.get_params() == original
    assert model.set_params(**original) is model
    np.testing.assert_array_equal(model.predict(X), before)

    for rejected in ({"unknown": 0}, {key: bad_value}, {key: new_value, "unknown": 0}):
        with pytest.raises(InvalidDataError):
            model.set_params(**rejected)
        assert model.get_params() == original
        np.testing.assert_array_equal(model.predict(X), before)

    assert model.set_params(**{key: new_value}) is model
    assert model.get_params() == {**original, key: new_value}
    with pytest.raises(NotFittedError):
        model.predict(X)

    X2 = np.column_stack((X[::-1, 0] + 1, [3.0, 1.0, 2.0, 4.0]))
    y2 = np.array([11.0, 11.0, 20.0, 20.0])
    assert model.fit(X2, y2) is model
    fresh = build().set_params(**{key: new_value}).fit(X2, y2)
    np.testing.assert_allclose(model.predict(X2), fresh.predict(X2))


def test_kmeans_accepts_X_alone_and_rejects_partial_update() -> None:
    X = np.array([[0.0], [2.0], [8.0], [10.0]])
    model = KMeans(n_clusters=2, seed=42).fit(X)
    original = model.get_params()
    labels = model.predict(X).copy()
    with pytest.raises(InvalidDataError):
        model.set_params(n_clusters=3, max_iter=0)
    assert model.get_params() == original
    np.testing.assert_array_equal(model.predict(X), labels)
    np.testing.assert_allclose(np.sort(model.cluster_centers_[:, 0]), [1.0, 9.0])
    assert model.inertia_ == pytest.approx(4.0)
