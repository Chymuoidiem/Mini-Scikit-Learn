# Đối chiếu chức năng, kiểm thử và sơ đồ lớp

**Mốc 2** · [Quyết định A11 và giao diện dùng chung](#a11)

**Mốc 1** · Bảng B08 và đối chiếu A08 ở mục 1–2.

Đề tài 06, Nhóm 10, mốc 1. Tài liệu này đối chiếu bảy chức năng trong
[docs/DeXuat.md](DeXuat.md) và [docs/scope.md](scope.md) với mã nguồn, bộ kiểm
thử (đối chiếu từ `pytest --collect-only -q` ở mốc 1 — 139 ca test) và sơ đồ
lớp [docs/ClassDiagram.drawio](ClassDiagram.drawio).

## 1. Bảng đối chiếu chức năng và kiểm thử

Chú thích người phụ trách: TV1 (A) – Đặng Phú Trí, TV2 (B) – Trương Nguyên Thắng, TV3 (C) – Nguyễn Khánh Huy.

| Chức năng | Mã việc & phụ trách | Trạng thái mốc 1 | Tệp và lớp/hàm ở mốc 1 | Ca test cụ thể (`pytest --collect-only -q`) | Phần bổ sung ở mốc 2 (tuần dự kiến) |
| --- | --- | --- | --- | --- | --- |
| F1. Mô hình | A02 (TV1), C04–C06 (TV3) | Hoàn thành phần mốc 1 | `src/minisk/base.py`: `Estimator`, `Regressor`<br>`src/minisk/linear.py`: `LinearRegression` | `tests/test_base.py`: `test_estimator_cannot_be_instantiated`, `test_regressor_cannot_be_instantiated`, `test_regressor_subclass_can_fit_and_predict`<br>`tests/test_linear.py`: `test_fit_learns_line`, `test_fit_handles_constant_column`, `test_fit_handles_duplicate_columns`, `test_predict_before_fit_raises`, `test_predict_requires_refit_after_param_change`, `test_predict_rejects_wrong_column_count`, `test_predict_rejects_1d_input`, `test_refit_replaces_previous_result`, `test_fit_without_intercept`, `test_coefficients_on_scaled_data` | Tuần 2: `Classifier` (`base.py`), `KNeighborsClassifier` (`neighbors.py`), `GaussianNB` (`naive_bayes.py`), `KMeans` (`cluster.py`) |
| F2. Tiền xử lý | A02 (TV1), B02, B05, B06 (TV2) | Hoàn thành phần mốc 1 | `src/minisk/base.py`: `Transformer`<br>`src/minisk/validation.py`: `check_X`, `check_X_y`<br>`src/minisk/preprocessing.py`: `StandardScaler` | `tests/test_base.py`: `test_transformer_cannot_be_instantiated`, `test_transformer_subclass_can_fit_and_transform`<br>`tests/test_validation.py`: `test_check_x_y_accepts_valid_inputs`, `test_check_x_y_converts_lists_to_float64`, `test_check_x_rejects_invalid_array`, `test_check_x_y_rejects_complex_arrays`, `test_check_x_y_rejects_column_vector_y`, `test_check_x_y_rejects_invalid_y`<br>`tests/test_scaler.py`: `test_scaler_learns_stats_and_handles_constant_column`, `test_scaler_transform_preserves_shape_and_zeros_constant_column`, `test_transform_before_fit_raises`, `test_transform_rejects_wrong_column_count`, `test_scaler_rejects_invalid_inputs`, `test_scaler_handles_float_constant_column`, `test_transform_test_split_keeps_train_stats_and_inputs_unchanged`, `test_refit_overwrites_previous_statistics`, `test_transform_rejects_non_finite_values` | Tuần 2: `MinMaxScaler`, `LabelEncoder` (`preprocessing.py`), `ReprMixin` (`mixins.py`), `check_is_fitted`, `check_n_features` (`validation.py`) |
| F3. Pipeline | A02, A05, A06 (TV1), C07 (TV3) | Hoàn thành phần mốc 1 (`Pipeline` đã hỗ trợ nhiều bước ở mốc 1, đã test 0 và 2 bước giả) | `src/minisk/base.py`: `Predictor`<br>`src/minisk/pipeline.py`: `Pipeline`<br>`src/minisk/__main__.py`: `main()` | `tests/test_base.py`: `test_predictor_accepts_class_with_matching_methods`<br>`tests/test_pipeline.py`: `test_pipeline_with_no_steps_matches_the_model`, `test_pipeline_fits_each_step_in_order_and_predict_does_not_fit`, `test_pipeline_keeps_its_own_step_tuple_and_exposes_read_only_properties`, `test_pipeline_rejects_predict_before_fit`, `test_failed_fit_blocks_predict_until_the_next_successful_fit`, `test_pipeline_validates_predict_input_before_transforming`<br>`tests/test_end_to_end.py`: `test_pipeline_predicts_unseen_samples`, `test_each_part_fits_once_on_train_only` | Tuần 2: thử `MinMaxScaler` với `KNeighborsClassifier` (kNN) và thêm `get_params`/`set_params` cho `Pipeline` |
| F4. Đánh giá | B03, B04, B07 (TV2), C02, C07 (TV3) | Hoàn thành phần mốc 1 | `src/minisk/data.py`: `Dataset`, `DataSplit`, `train_test_split`<br>`src/minisk/metrics.py`: `mean_squared_error` | `tests/test_data.py`: `test_dataset_from_arrays_and_len`, `test_dataset_keeps_copy_when_source_changes`, `test_dataset_properties_return_copies`, `test_dataset_rejects_invalid_inputs`, `test_datasplit_is_frozen`<br>`tests/test_split.py`: `test_train_test_split_ordered_six_samples`, `test_train_test_split_shuffle_is_reproducible`, `test_train_test_split_float_test_size`, `test_train_test_split_rejects_empty_splits`, `test_train_test_split_rejects_invalid_test_size`, `test_train_test_split_rejects_invalid_dataset`, `test_train_test_split_rejects_single_sample_dataset`, `test_split_partitions_samples_and_preserves_xy_pairs`, `test_same_seed_yields_identical_shuffled_splits`, `test_different_seeds_change_shuffled_order`<br>`tests/test_metrics.py`: `test_mse_0`, `test_mse_half`, `test_mse_rejects_column_vector`, `test_mse_rejects_2d_arrays`, `test_mse_rejects_empty_arrays`, `test_mse_rejects_nan`, `test_mse_rejects_inf`, `test_mse_rejects_different_lengths`, `test_mse_rejects_non_real_dtype`, `test_mse_returns_python_float`<br>`tests/test_end_to_end.py`: `test_pipeline_predicts_unseen_samples` | Tuần 3: `KFold`, `cross_val_score` (`model_selection.py`); `accuracy_score`, `precision_score`, `recall_score`, `neg_mse`, `silhouette_score` (`metrics.py`) |
| F5. Tham số | A03 (TV1), C04–C06 (TV3) | Hoàn thành phần mốc 1 | `src/minisk/base.py`: `Estimator.get_params`, `Estimator.set_params`, `_validate_param`, `__repr__`, `Regressor.score_mse`<br>`src/minisk/linear.py`: `fit_intercept` | `tests/test_base.py`: `test_get_params_returns_a_copy`, `test_set_params_rejects_unknown_keys_without_updating`, `test_set_params_requires_refit_when_value_changes`, `test_set_params_keeps_fit_when_value_is_unchanged`, `test_repr_shows_current_params`, `test_score_mse_uses_model_predictions`, `test_set_params_rejects_invalid_fit_intercept`<br>`tests/test_linear.py`: `test_params_follow_base_class`, `test_fit_intercept_rejects_non_bool`, `test_rejected_params_keep_model_unchanged`, `test_editing_get_params_copy_keeps_model_unchanged`, `test_score_mse_matches_hand_calculation` | Tuần 3: `GridSearchCV`, `CVTask`, `SupervisedTask`, `KMeansTask`, `CVResult` (`model_selection.py`) |
| F6. Lưu và chạy | A06 (TV1), B01 (TV2), C09 (TV3) | Hoàn thành phần mốc 1. C09 chạy `python -m minisk` ngoài thư mục repo, kiểm tra mã thoát 0, 4 mẫu học, 2 mẫu kiểm tra, dự đoán gần `[9, 11]` (`atol=1e-8`, `rtol=0`) và `0 <= MSE < 1e-10`. | `src/minisk/__main__.py`: `main()` tự tạo 6 mẫu theo `y = 2x + 1`<br>Dữ liệu đối chiếu: `data/regression.csv`, `docs/data.md`, `tests/conftest.py` | `tests/test_package.py`: `test_module_imports_without_output`<br>`tests/test_cli.py`: `test_demo_prints_expected_results` | Tuần 3: `save_model`, `load_model`, `JsonModelFile` (`persistence.py`); ngoại lệ riêng `MiniSKError`, `InvalidDataError`, `NotFittedError` (`errors.py`); bộ Iris và hồi quy cục bộ |
| F7. Đối chiếu | B01 (TV2), C06–C07 (TV3) | Mốc 1 đã đối chiếu tính tay; so sánh trực tiếp với `scikit-learn` còn mở sang mốc 2 | `docs/data.md`: kết quả tính tay 6 mẫu<br>`tests/test_end_to_end.py`: so `[9, 11]` (`atol=1e-8, rtol=0`), từng thống kê và `MSE < 1e-10` | `tests/test_linear.py`: `test_coefficients_on_scaled_data`, `test_score_mse_matches_hand_calculation`<br>`tests/test_scaler.py`: `test_scaler_learns_stats_and_handles_constant_column`, `test_scaler_transform_preserves_shape_and_zeros_constant_column`, `test_transform_test_split_keeps_train_stats_and_inputs_unchanged`<br>`tests/test_end_to_end.py`: `test_pipeline_predicts_unseen_samples`, `test_each_part_fits_once_on_train_only` | Tuần 3: so sánh trực tiếp với `scikit-learn` trên cùng dữ liệu trong `tests/` và giải thích khác biệt thiết kế trong báo cáo |

## 2. Đối chiếu mã nguồn mốc 1 với sơ đồ lớp (A04, A08)

### Các lớp và hàm đã triển khai

- `src/minisk/types.py`: `Array = NDArray[np.float64]`.
- `src/minisk/validation.py`: `check_X(X: ArrayLike) -> Array`, `check_X_y(X: ArrayLike, y: ArrayLike) -> tuple[Array, Array]`.
- `src/minisk/data.py`: `Dataset` (`_X`, `_y`, `X`, `y`, `from_arrays`, `__len__`), `DataSplit` (`frozen=True`, `train`, `test`), `train_test_split(dataset, test_size=0.25, shuffle=False, seed=42) -> DataSplit`.
- `src/minisk/base.py`: `Estimator` (`_params`, `_is_fitted`, `get_params`, `set_params`, `_validate_param`, `__repr__`, `fit`, `predict`), `Regressor` (`score_mse`), `Transformer` (`fit`, `transform`), `Predictor` (`Protocol`).
- `src/minisk/linear.py`: `LinearRegression` (`fit_intercept`, `coef_`, `intercept_`, `n_features_in_`, `_validate_param`, `fit`, `predict`).
- `src/minisk/metrics.py`: `mean_squared_error(y_true: Array, y_pred: Array) -> float`.
- `src/minisk/pipeline.py`: `Pipeline` (`_steps`, `_model`, `_is_fitted`, `steps`, `model`, `fit`, `predict`, `__repr__`).
- `src/minisk/preprocessing.py`: `StandardScaler` kế thừa `Transformer`. Cả `fit` và `transform` đều nhận `ArrayLike`.

### Phạm vi sơ đồ và kiểm thử

- **A08.** [Sơ đồ lớp](ClassDiagram.png) và [tệp nguồn](ClassDiagram.drawio) mô tả cả hai mốc. Khi đối chiếu với mã mốc 1, dùng tên lớp `Dataset` trong `data.py` và kiểu đầu vào `ArrayLike` của `StandardScaler`.
- **F3.** Sơ đồ đã thể hiện quan hệ phụ thuộc của `Pipeline` vào `validation.py`. Phương thức `fit` gọi `check_X_y`, còn `predict` gọi `check_X`. Ở mốc 1, nhóm đã kiểm thử pipeline không có bước biến đổi và pipeline có hai bộ biến đổi giả. Tuần 2 sẽ thử nhiều bước với bộ biến đổi và bộ phân loại thực tế.
- **F6.** C09 kiểm tra kết quả demo từ bản cài. Việc lưu và tải lại mô hình trong `persistence.py` thuộc mốc 2.

<a id="a11"></a>

## 3. A11 · Điểm xuất phát của mốc 2

**Dùng cả [nguồn UML](ClassDiagram.drawio) và [ảnh PNG](ClassDiagram.png)
từ [PR #33](https://github.com/Chymuoidiem/Mini-Scikit-Learn/pull/33).**
PR đã gộp vào `main` lúc 12:10 ngày 29/12/2026 (UTC+7), tại
[`fff5968`](https://github.com/Chymuoidiem/Mini-Scikit-Learn/commit/fff5968bcf1f555ca5d878df51210a568f5f095d).
Giữ [tag `moc1`](https://github.com/Chymuoidiem/Mini-Scikit-Learn/tree/moc1)
ở commit đã nộp `0f355b3`.

- Các mục màu hồng là thiết kế cần triển khai. Ví dụ, `model_selection.py`
  chưa có tại `fff5968`. Các quy ước dưới đây dùng cho PR mốc 2.
### Giao diện cho B10, C10 và A12

| Thành phần | Quy ước triển khai |
| --- | --- |
| Mảng số | Giữ `Array = NDArray[np.float64]`. `X` có dạng `(n, d)`, `n, d > 0`. `y` và kết quả `predict` có dạng `(n,)`. Chỉ nhận số thực hữu hạn, từ chối bool, số phức và vectơ cột cho `y`. |
| Kiểu dùng chung trong `types.py` | `Indices = NDArray[np.intp]`, `Scalar = bool \| int \| float \| str`, `Params = dict[str, Scalar]`, `Grid = dict[str, Sequence[Scalar]]`. Giữ `dict[str, object]` cho `get_params()` vì Pipeline chứa cả đối tượng. |
| `errors.py` | `MiniSKError(Exception)`, `InvalidDataError(MiniSKError, ValueError)` và `NotFittedError(MiniSKError, RuntimeError)`. Bắt được qua lỗi gốc lẫn kiểu cũ. |
| `validation.py` | Giữ `check_X(X)`, `check_X_y(X, y)`. Thêm `check_is_fitted(is_fitted: bool) -> None` và `check_n_features(X: Array, n: int) -> None`. Kiểm trạng thái trước, sau đó kiểm X và số cột. Chưa học báo `NotFittedError`, dữ liệu sai báo `InvalidDataError`. Giữ từ khóa lỗi đang được test, kể cả `fit`, `1D`, `2D`, `NaN`, `số phức` và số cột thực tế trước số cột đã học. |
| `Predictor` và `Classifier` | Giữ `fit(X, y) -> Self`, `predict(X) -> Array`. Lớp con học `classes_` tăng dần và `n_features_in_`. `_class_scores(X)` trả ma trận `(n, số lớp)`. `Classifier.predict` kiểm tra rồi trả `classes_[scores.argmax(axis=1)]`. Hòa chọn nhãn nhỏ nhất. |
| `Pipeline` | Giữ 0 đến nhiều Transformer theo thứ tự và một Predictor. `get_params()` trả dict mới. Với `set_params(*, steps=None, model=None)`, `None` giữ nguyên và `steps=()` xóa mọi bước. Kiểm cả hai trước khi thay. Cấu hình đổi hoặc fit lỗi thì chặn predict đến lần fit thành công. |
| `ReprMixin` | Theo phần 05 của UML, `Transformer` kế thừa `ReprMixin`, `MinMaxScaler` nhận qua `Transformer`, `LabelEncoder` nhận trực tiếp. Giữ `StandardScaler.__repr__` hiện tại. A15 kiểm phương thức thực tế trên hai lớp mới. |

### Tham số và dữ liệu kiểm thử

| Mô hình | Giá trị mặc định | Điều kiện và ca kiểm |
| --- | --- | --- |
| `LinearRegression` | `fit_intercept=True` | Chỉ nhận bool. Giữ bài hồi quy 4/2, dự đoán gần `[9, 11]` với `atol=1e-8`, `rtol=0`. |
| `KNeighborsClassifier` | `n_neighbors=5` | Số nguyên dương, tối đa bằng số mẫu học. Khoảng cách Euclid bằng nhau ưu tiên thứ tự train. Với `x=[0,2,5,9]`, `y=[2,2,8,8]`, tại `x=4` các giá trị k bằng 1, 2, 3 lần lượt cho 8, 2, 2. |
| `GaussianNB` | `var_smoothing=1e-9` | Số dương hữu hạn. Dùng `ddof=0`, bảo đảm phương sai dương cả ở cột hằng. Với `x=[0,2,8,10]`, `y=[2,2,8,8]`, trung bình lớp là 1 và 9. |
| `KMeans` | `n_clusters=3`, `max_iter=100`, `seed=42` | Số cụm và số vòng là số nguyên dương, số cụm tối đa bằng số mẫu học. Seed nguyên không âm. `fit(X, y=None)` bỏ qua y. Với bốn điểm 0, 2, 8, 10 và hai cụm, kỳ vọng tâm 1 và 9, inertia bằng 4. |

- Không nhận bool thay cho tham số số học. `get_params()` trả bản sao.
  `set_params` từ chối khóa lạ hoặc giá trị sai trước khi cập nhật.
  Giữ trạng thái nếu cấu hình không đổi. Đổi giá trị thì phải fit lại.
- B11 giữ [CSV hồi quy](../data/regression.csv) và chuẩn bị [Iris từ UCI](https://archive.ics.uci.edu/dataset/53/iris)
  gồm 150 hàng, 4 cột số và 3 loài, mỗi loài 50 hàng. Ghi nguồn, giấy phép,
  thứ tự hàng và tên lớp. Chia theo chỉ số chung 120/30, `shuffle=True`,
  `seed=42`. Giữ nhãn chuỗi riêng, học `LabelEncoder` trên nhãn train.
  Không đưa ID hoặc nhãn vào X. Dùng lại đúng chỉ số khi đối chiếu.
- C10 giữ thư viện lõi chỉ dùng Python và NumPy. Chỉ cài `scikit-learn`
  trong nhóm `dev` và import ở test. Giữ fixture `regression_data`, thêm
  ca nhãn 2 và 8 cùng ID hàng để phát hiện rò rỉ. Với CV, mỗi fold tạo
  mới model và các bước học từ dữ liệu, chỉ fit trên phần train của fold.

### Kiểm tra tại fff5968

Sau khi [cài nhóm dev](../README.md), chạy từ thư mục gốc trên Python
3.12.14, NumPy 2.6.0. Đây là số đo trước khi thêm mã mốc 2.

| Lệnh | Kết quả |
| --- | --- |
| `git rev-parse "moc1^{commit}"` | `0f355b34a0eecb5119e330a23ed1e9e4f1100d1c` |
| `git diff --name-only moc1 fff5968` | `docs/ClassDiagram.drawio`, `docs/ClassDiagram.png` |
| `ruff check .` | Đạt |
| `mypy --strict src` | Đạt trên 10 tệp |
| `pytest --cov=src --cov-report=term-missing` | 139 test đạt, độ bao phủ 90% (252/281 câu lệnh). Riêng `__main__.py` ghi nhận 0% khi test CLI chạy qua tiến trình con. |
| `python -m minisk` | 4 mẫu học, 2 mẫu thử, dự đoán xấp xỉ `[9, 11]`, MSE `7.888609052210118e-30` |
