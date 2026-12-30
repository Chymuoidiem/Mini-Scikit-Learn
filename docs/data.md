# Dữ liệu kiểm tra sáu mẫu

Đề tài 06, mốc 1. Tài liệu này chốt bộ sáu mẫu dùng chung cho kiểm thử đơn vị,
luồng `Pipeline` và lệnh `python -m minisk`. Dữ liệu khớp với
[data/regression.csv](../data/regression.csv) và fixture `regression_data`
trong [tests/conftest.py](../tests/conftest.py).

## Bảng dữ liệu gốc

`X` có dạng `(6, 2)` kiểu `float64`, `y` có dạng `(6,)` kiểu `float64`.
Quy luật là `y = 2x + 1` với `x` ở cột đầu tiên. Cột thứ hai giữ hằng số `7.0`
trên cả sáu mẫu để kiểm tra trường hợp phương sai bằng `0`.

| Mẫu | Tập sau khi chia | `X[:, 0]` | `X[:, 1]` | `y` |
| --- | --- | --- | --- | --- |
| 0 | Huấn luyện | 0.0 | 7.0 | 1.0 |
| 1 | Huấn luyện | 1.0 | 7.0 | 3.0 |
| 2 | Huấn luyện | 2.0 | 7.0 | 5.0 |
| 3 | Huấn luyện | 3.0 | 7.0 | 7.0 |
| 4 | Kiểm tra | 4.0 | 7.0 | 9.0 |
| 5 | Kiểm tra | 5.0 | 7.0 | 11.0 |

## Cách tách tập

Đóng gói bằng `Dataset.from_arrays(X, y)` rồi chia bằng chỉ số chung:

```python
split = train_test_split(dataset, test_size=2, shuffle=False, seed=42)
```

Khi `shuffle=False`, 4 mẫu đầu (`0..3`) thuộc `split.train` và 2 mẫu cuối
(`4..5`) thuộc `split.test`:

- `X_train` có dạng `(4, 2)`: `[[0, 7], [1, 7], [2, 7], [3, 7]]`
- `y_train` có dạng `(4,)`: `[1, 3, 5, 7]`
- `X_test` có dạng `(2, 2)`: `[[4, 7], [5, 7]]`
- `y_test` có dạng `(2,)`: `[9, 11]`

## Kết quả tính tay

1. `StandardScaler.fit(X_train)` tính thống kê với `ddof=0`:
   - `mean_ = [1.5, 7.0]`
   - Cột đầu có phương sai `((-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2) / 4 = 1.25`,
     suy ra độ lệch chuẩn `sqrt(1.25) ≈ 1.11803399`.
   - Cột thứ hai có độ lệch chuẩn bằng `0.0`, đổi hệ số chia thành `1.0` nên
     `scale_ = [sqrt(1.25), 1.0]`.
2. `StandardScaler.transform(X_train)` trả ma trận `(4, 2)` có cột thứ hai
   toàn `0.0`, cột đầu là `[-1.5, -0.5, 0.5, 1.5] / sqrt(1.25)`.
3. `LinearRegression(fit_intercept=True)` học trên tập huấn luyện đã chuẩn hóa
   cho `intercept_ = 4.0` và `coef_ = [sqrt(5), 0.0]`.
4. Biến đổi `X_test` bằng thống kê của `X_train` (không gọi `fit` lại trên tập
   kiểm tra):
   - `[4, 7]` thành `[2.5 / sqrt(1.25), 0.0]`, dự đoán `(2.5 / sqrt(1.25)) * sqrt(5) + 4 = 9.0`.
   - `[5, 7]` thành `[3.5 / sqrt(1.25), 0.0]`, dự đoán `(3.5 / sqrt(1.25)) * sqrt(5) + 4 = 11.0`.
5. Đối chiếu `y_test = [9.0, 11.0]` và `y_pred = [9.0, 11.0]`:
   - Kết quả tính tay `MSE = 0.0`.
   - Khi kiểm thử số thực: so `y_pred` với `[9.0, 11.0]` dùng `atol=1e-8, rtol=0`
     và kiểm tra `0.0 <= MSE < 1e-10`.

## Bộ dữ liệu Iris (B11, mốc 2)

Tệp [data/iris.csv](../data/iris.csv) được tải từ bộ dữ liệu Iris gốc trên
UCI Machine Learning Repository và lưu cục bộ để chạy kiểm thử ngoại tuyến.

- **Nguồn:** UCI Machine Learning Repository, Dataset ID 53 —
  <https://archive.ics.uci.edu/dataset/53/iris> (DOI: `10.24432/C56C76`,
  tác giả R. A. Fisher, 1936).
- **Giấy phép:** Creative Commons Attribution 4.0 International (`CC BY 4.0`).
- **Tệp gốc:** `iris.data` (`4.551` byte, SHA-256:
  `6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0`). Khi lưu
  thành `data/iris.csv`, nhóm chỉ thêm dòng tiêu đề và giữ nguyên toàn bộ 150
  hàng theo đúng thứ tự gốc, không có cột ID.
- **Thứ tự cột:** bốn cột đặc trưng số `sepal_length`, `sepal_width`,
  `petal_length`, `petal_width` (đơn vị cm, đọc thành `X` dạng `(150, 4)` kiểu
  `float64`) và cột nhãn chuỗi `species` (đọc riêng thành `list[str]`, không
  đưa vào `X`).
- **Thứ tự lớp (mỗi lớp 50 mẫu):**
  - Hàng `0..49`: `Iris-setosa`
  - Hàng `50..99`: `Iris-versicolor`
  - Hàng `100..149`: `Iris-virginica`
- **Hàm đọc:** `load_iris()` và `load_regression()` trong
  [src/minisk/datasets.py](../src/minisk/datasets.py) dùng mô-đun chuẩn `csv`
  cùng `check_X`/`check_X_y`, cho phép truyền đường dẫn tùy chỉnh.
- **Quy ước chia tập ở mốc 2:** chia theo chỉ số hàng chung 120/30 với
  `shuffle=True`, `seed=42`; giữ nhãn chuỗi riêng và học `LabelEncoder` chỉ
  trên nhãn tập huấn luyện. Dùng lại đúng dãy chỉ số đó khi đối chiếu với
  scikit-learn ở F7.
