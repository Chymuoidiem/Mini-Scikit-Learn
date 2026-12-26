# Đối chiếu chức năng, kiểm thử và sơ đồ lớp (B08)

Đề tài 06, Nhóm 10, mốc 1. Tài liệu này đối chiếu bảy chức năng trong
[docs/DeXuat.md](DeXuat.md) và [docs/scope.md](scope.md) với mã nguồn, bộ kiểm
thử và sơ đồ lớp [docs/ClassDiagram.drawio](ClassDiagram.drawio).

## 1. Bảng đối chiếu chức năng và kiểm thử

| Chức năng | Tệp và lớp/hàm ở mốc 1 | Kiểm thử mốc 1 | Phần bổ sung ở mốc 2 (tuần dự kiến) |
| --- | --- | --- | --- |
| F1. Mô hình | `src/minisk/base.py`: `Estimator`, `Regressor`<br>`src/minisk/linear.py`: `LinearRegression` | `tests/test_base.py`<br>`tests/test_linear.py` | Tuần 2: `Classifier` (`base.py`), `KNeighborsClassifier` (`neighbors.py`), `GaussianNB` (`naive_bayes.py`), `KMeans` (`cluster.py`) |
| F2. Tiền xử lý | `src/minisk/base.py`: `Transformer`<br>`src/minisk/validation.py`: `check_X`, `check_X_y`<br>`src/minisk/preprocessing.py`: `StandardScaler` | `tests/test_validation.py`<br>`tests/test_scaler.py` | Tuần 2: `MinMaxScaler`, `LabelEncoder` (`preprocessing.py`), `ReprMixin` (`mixins.py`), `check_is_fitted`, `check_n_features` (`validation.py`) |
| F3. Pipeline | `src/minisk/base.py`: `Predictor`<br>`src/minisk/pipeline.py`: `Pipeline` | `tests/test_pipeline.py`<br>`tests/test_end_to_end.py` | Tuần 2: nối nhiều bước biến đổi, đổi mô hình cuối cho bài toán phân loại, mở rộng `get_params`/`set_params` cho `Pipeline` |
| F4. Đánh giá | `src/minisk/data.py`: `Dataset`, `DataSplit`, `train_test_split`<br>`src/minisk/metrics.py`: `mean_squared_error` | `tests/test_data.py`<br>`tests/test_split.py`<br>`tests/test_metrics.py` | Tuần 3: `KFold`, `cross_val_score` (`model_selection.py`); `accuracy_score`, `precision_score`, `recall_score`, `neg_mse`, `silhouette_score` (`metrics.py`) |
| F5. Tham số | `src/minisk/base.py`: `Estimator.get_params`, `Estimator.set_params`, `_validate_param`, `__repr__`<br>`src/minisk/linear.py`: `fit_intercept` | `tests/test_base.py`<br>`tests/test_linear.py` | Tuần 3: `GridSearchCV`, `CVTask`, `SupervisedTask`, `KMeansTask`, `CVResult` (`model_selection.py`) |
| F6. Lưu và chạy | `data/regression.csv`, `docs/data.md`, `tests/conftest.py`<br>`src/minisk/__main__.py`: `main()` | `tests/test_package.py`<br>`tests/test_cli.py` | Tuần 3: `save_model`, `load_model`, `JsonModelFile` (`persistence.py`); ngoại lệ riêng `MiniSKError`, `InvalidDataError`, `NotFittedError` (`errors.py`); bộ Iris và hồi quy cục bộ |
| F7. Đối chiếu | `docs/data.md`: kết quả tính tay 6 mẫu<br>`tests/test_end_to_end.py`: so dự đoán `[9, 11]` (`atol=1e-8`) và `MSE < 1e-10` | `tests/test_linear.py`<br>`tests/test_scaler.py`<br>`tests/test_end_to_end.py` | Tuần 3: đối chiếu trực tiếp với `scikit-learn` trên cùng tập dữ liệu trong `tests/` và giải thích khác biệt thiết kế trong báo cáo |

## 2. Đối chiếu mã nguồn mốc 1 với `docs/ClassDiagram.drawio` (A04)

### Các phần đã khớp hoàn toàn

- `src/minisk/types.py`: `Array = NDArray[np.float64]`.
- `src/minisk/validation.py`: `check_X(X: ArrayLike) -> Array`, `check_X_y(X: ArrayLike, y: ArrayLike) -> tuple[Array, Array]`.
- `src/minisk/data.py`: `Dataset` (`_X`, `_y`, `X`, `y`, `from_arrays`, `__len__`), `DataSplit` (`frozen=True`, `train`, `test`), `train_test_split(dataset, test_size=0.25, shuffle=False, seed=42) -> DataSplit`.
- `src/minisk/base.py`: `Estimator` (`_params`, `_is_fitted`, `get_params`, `set_params`, `_validate_param`, `__repr__`, `fit`, `predict`), `Regressor` (`score_mse`), `Transformer` (`fit`, `transform`), `Predictor` (`Protocol`).
- `src/minisk/preprocessing.py`: `StandardScaler` (`mean_`, `scale_`, `n_features_in_`, `_is_fitted`, `fit`, `transform`, `__repr__`).
- `src/minisk/linear.py`: `LinearRegression` (`fit_intercept`, `coef_`, `intercept_`, `n_features_in_`, `_validate_param`, `fit`, `predict`).
- `src/minisk/metrics.py`: `mean_squared_error(y_true: Array, y_pred: Array) -> float`.
- `src/minisk/pipeline.py`: `Pipeline` (`_steps`, `_model`, `_is_fitted`, `steps`, `model`, `fit`, `predict`, `__repr__`).
- Các thành phần mở rộng ở mốc 2 đều đã được gắn nhãn `M2` hoặc tô màu tím phân biệt rõ với phần chạy ở mốc 1.

### Ghi chú nhỏ cho A08 khi đồng bộ sơ đồ và xuất PNG

1. **Quan hệ phụ thuộc của `Pipeline`:** Trong `src/minisk/pipeline.py`, `Pipeline.fit` và `Pipeline.predict` có gọi `check_X_y` và `check_X` từ `validation.py`. Khi rà lại A08 có thể cân nhắc bổ sung mũi tên phụ thuộc (`Dependency`) từ `Pipeline` tới `validation.py` cho đồng bộ với `Dataset`, `StandardScaler` và `LinearRegression` (hoặc giữ giản lược để tránh cắt nét vẽ và ghi chú rõ).
2. **Xuất ảnh PNG:** Sau khi chốt nguồn `.drawio` ở A08, xuất thêm tệp `docs/ClassDiagram.png` cùng phiên bản để đóng gói nộp mốc 1.
