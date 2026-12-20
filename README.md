# Mini scikit-learn

Đề tài 06, mốc 1. Khung dự án dùng Python 3.12 trở lên và NumPy.
Lệnh `python -m minisk` hiện kiểm tra gói có khởi động được hay không.
Các lớp và thuật toán còn chờ nhóm triển khai.

## Chạy trên Windows

Mở PowerShell trong thư mục chứa `pyproject.toml`. Nếu đã cài môi trường
`.venv` trên máy này, có thể bắt đầu từ lệnh thứ ba.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m minisk
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\mypy.exe --strict src
.\.venv\Scripts\pytest.exe
```

Trên Linux hoặc macOS, tạo môi trường bằng `python3 -m venv .venv`, chạy
`source .venv/bin/activate` rồi `python -m pip install -e ".[dev]"`.
Khi môi trường đã kích hoạt, dùng `python -m minisk`, `ruff check .`,
`mypy --strict src` và `pytest`. Xem độ bao phủ với
`pytest --cov=src --cov-report=term-missing`.

## Phân công

| Thành viên | Mô-đun trong src/minisk | Phần việc |
| --- | --- | --- |
| TV1 | __init__.py, __main__.py, types.py, base.py, pipeline.py | API, Pipeline, tích hợp, CI và kết quả kiểm tra |
| TV2 | validation.py, data.py, preprocessing.py | Kiểm tra dữ liệu, chia tập, chuẩn hóa và thông tin repo |
| TV3 | linear.py, metrics.py | Hồi quy tuyến tính, MSE, kiểm thử tích hợp và đề xuất |
| Cả nhóm | tests/conftest.py, README.md, docs/ | Dữ liệu dùng chung, tài liệu và sơ đồ |

Mỗi người viết kiểm thử cho mô-đun mình phụ trách. Các tệp Python ghi mã
công việc ở đầu tệp. Mỗi nhánh thay đổi cần có người khác duyệt trên GitHub.
Quy trình trong [check.yml](.github/workflows/check.yml) chạy với Python 3.12.

## Mục tiêu demo A06

Chia [sáu mẫu hồi quy](data/regression.csv) theo thứ tự với 4 mẫu huấn luyện
và 2 mẫu kiểm tra. Cột đầu là x, cột thứ hai luôn bằng 7. Đích y = 2x + 1.
Chỉ học thống kê chuẩn hóa trên tập huấn luyện. Sau khi tích hợp, dự đoán
mong đợi là 9 và 11 với MSE dưới 1e-10. Fixture `regression_data` tự tạo
dữ liệu tương đương trong bộ test để có thể chạy khi ZIP không kèm data/.

![Kiến trúc mốc 1](docs/architecture.png)

## Trước khi nộp

- Hoàn thiện [bản nháp đề xuất](docs/DeXuat.pdf) với số nhóm, tên và MSSV thật.
- Tự vẽ UML trong [ClassDiagram.drawio](docs/ClassDiagram.drawio) và xuất lại PNG.
  Tệp ban đầu là trang làm việc có nhãn bản nháp.
- Cập nhật [Repo.txt](Repo.txt) sau khi có URL GitHub và kiểm tra quyền đọc.
- Sau khi chốt mã, chạy lại ba lệnh và thay nội dung [KiemTra.txt](KiemTra.txt)
  bằng kết quả trên phiên bản chấm. Kết quả ban đầu chỉ kiểm tra khung dự án.
- Gắn tag `moc1` đúng phiên bản nộp. Loại môi trường ảo, bộ nhớ đệm và .git khỏi ZIP.
