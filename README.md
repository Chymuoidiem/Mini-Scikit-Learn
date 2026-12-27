# Mini scikit-learn

Đề tài 06 · Nhóm 10 · Mốc 1

`minisk` là thư viện học máy cổ điển dùng Python và NumPy. Ở Mốc 1, nhóm đã
triển khai luồng hồi quy tuyến tính với `Dataset`, `StandardScaler`,
`LinearRegression` và `Pipeline`. Demo chia dữ liệu thành tập huấn luyện
và tập kiểm tra, sau đó in dự đoán và sai số bình phương trung bình (MSE).

## Cài đặt và chạy demo

Cần **Python 3.12 trở lên**. Mở terminal tại thư mục chứa `pyproject.toml`.
Nhóm phụ thuộc `dev` cài thêm các công cụ kiểm tra của dự án.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m minisk
```

### Linux và macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m minisk
```

## Kết quả demo A06

Demo tự tạo sáu mẫu theo quy luật `y = 2x + 1`, với cột đặc trưng thứ hai
luôn bằng `7`. `Pipeline` học thống kê chuẩn hóa và huấn luyện mô hình
trên bốn mẫu đầu, rồi dùng trạng thái đã học để dự đoán hai mẫu còn lại.

Ví dụ đầu ra trên Python 3.12

```text
train_samples=4
test_samples=2
predictions=[8.999999999999998, 10.999999999999996]
mse=7.888609052210118e-30
```

Lệnh kết thúc với mã `0`. Phần thập phân có thể chênh nhẹ giữa các môi
trường. Tiêu chí nghiệm thu là dự đoán gần `[9, 11]` với sai số tuyệt đối
tối đa `1e-8` và `0 <= MSE < 1e-10`.

## Kiểm tra mã nguồn

Chạy từ thư mục gốc sau khi cài `.[dev]`.

Trên Windows (PowerShell)

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m mypy --strict src
.\.venv\Scripts\python.exe -m pytest
```

Trên Linux và macOS, dùng môi trường ảo đã kích hoạt.

```bash
ruff check .
mypy --strict src
pytest
```

Có thể xem độ bao phủ với `pytest --cov=src --cov-report=term-missing`
trong môi trường ảo đã kích hoạt. Bộ kiểm thử dùng dữ liệu cục bộ và chạy
được ngoại tuyến sau khi cài phụ thuộc.

## Thành viên và phân công

| Thành viên | Phần phụ trách |
| --- | --- |
| Đặng Phú Trí | Giao diện chung, Pipeline, lệnh demo và tích hợp |
| Trương Nguyên Thắng | Kiểm tra dữ liệu, chia tập và tiền xử lý |
| Nguyễn Khánh Huy | Mô hình hồi quy, chỉ số đánh giá và kiểm thử tích hợp |

## Tài liệu trong repo

- [Đề xuất đồ án](docs/DeXuat.pdf) và [phạm vi theo từng mốc](docs/scope.md)
- [Bảng đối chiếu chức năng và kiểm thử](docs/trace.md)
- [Dữ liệu sáu mẫu và kết quả tính tay](docs/data.md)
- [Địa chỉ repo và tag nộp bài](Repo.txt)
