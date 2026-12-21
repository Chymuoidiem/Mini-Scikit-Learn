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
