"""TV2 · B14. Thuật toán phân cụm KMeans không giám sát."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from minisk.base import Estimator
from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import check_is_fitted, check_n_features, check_X


class KMeans(Estimator):
    """Phân cụm K-means lặp gán điểm và cập nhật tâm bằng RNG cục bộ."""

    # Chỉ có giá trị sau khi gọi fit thành công
    cluster_centers_: Array
    labels_: Array
    inertia_: float
    n_features_in_: int

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, seed: int = 42) -> None:
        super().__init__(n_clusters=n_clusters, max_iter=max_iter, seed=seed)
        self._validate_param("n_clusters", n_clusters)
        self._validate_param("max_iter", max_iter)
        self._validate_param("seed", seed)

    @property
    def n_clusters(self) -> int:
        """Số cụm cần phân chia."""
        value = self._params["n_clusters"]
        assert isinstance(value, int)
        return value

    @property
    def max_iter(self) -> int:
        """Số vòng lặp tối đa khi cập nhật tâm cụm."""
        value = self._params["max_iter"]
        assert isinstance(value, int)
        return value

    @property
    def seed(self) -> int:
        """Hạt giống cho bộ sinh số ngẫu nhiên cục bộ."""
        value = self._params["seed"]
        assert isinstance(value, int)
        return value

    def _validate_param(self, key: str, value: object) -> None:
        """Kiểm n_clusters, max_iter nguyên dương và seed nguyên không âm, loại bool."""
        if key in ("n_clusters", "max_iter"):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidDataError(f"{key} phải là số nguyên dương, nhận {value!r}")
        elif key == "seed":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise InvalidDataError(f"seed phải là số nguyên không âm, nhận {value!r}")

    def _assign_and_inertia(self, X: Array, centers: Array) -> tuple[NDArray[np.intp], float]:
        diff = X[:, np.newaxis, :] - centers[np.newaxis, :, :]
        sq_distances = np.sum(diff * diff, axis=2, dtype=np.float64)
        # argmin luôn chọn chỉ số cụm nhỏ nhất khi khoảng cách bằng nhau
        labels_int: NDArray[np.intp] = np.argmin(sq_distances, axis=1)
        row_idx = np.arange(X.shape[0])
        inertia = float(np.sum(sq_distances[row_idx, labels_int], dtype=np.float64))
        return labels_int, inertia

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Học tâm cụm từ X bằng RNG cục bộ và bỏ qua y để giữ hợp đồng Predictor."""
        del y
        self._is_fitted = False
        X_arr = check_X(X)
        if self.n_clusters > X_arr.shape[0]:
            raise InvalidDataError(
                f"n_clusters={self.n_clusters} lớn hơn số mẫu học {X_arr.shape[0]}"
            )

        rng = np.random.default_rng(self.seed)
        init_indices = rng.choice(X_arr.shape[0], size=self.n_clusters, replace=False)
        # Sao chép để tâm cụm không dùng chung vùng nhớ với mảng đầu vào
        centers: Array = X_arr[init_indices].copy()

        for _ in range(self.max_iter):
            labels_int, _ = self._assign_and_inertia(X_arr, centers)
            new_centers: Array = centers.copy()
            for cluster_id in range(self.n_clusters):
                members = X_arr[labels_int == cluster_id]
                # Cụm rỗng giữ nguyên tâm cũ để tránh chia cho 0 và sinh NaN
                if members.shape[0] > 0:
                    new_centers[cluster_id] = members.mean(axis=0, dtype=np.float64)
            if np.allclose(new_centers, centers, rtol=0.0, atol=1e-12):
                centers = new_centers
                break
            centers = new_centers

        # Tính lại nhãn gán và inertia theo tâm cuối, kể cả khi dừng do chạm max_iter
        final_labels, final_inertia = self._assign_and_inertia(X_arr, centers)
        self.cluster_centers_ = centers
        self.labels_ = final_labels.astype(np.float64)
        self.inertia_ = final_inertia
        self.n_features_in_ = int(X_arr.shape[1])
        self._is_fitted = True
        return self

    def predict(self, X: ArrayLike) -> Array:
        """Gán mỗi mẫu của X vào chỉ số cụm có tâm gần nhất."""
        check_is_fitted(self._is_fitted)
        X_arr = check_X(X)
        check_n_features(X_arr, self.n_features_in_)
        labels_int, _ = self._assign_and_inertia(X_arr, self.cluster_centers_)
        labels: Array = labels_int.astype(np.float64)
        return labels
