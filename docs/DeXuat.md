# Đề xuất đồ án: Mini scikit-learn

Môn Phương pháp lập trình hướng đối tượng (Python), học kỳ 1, 2026–2027.

- **Đề tài:** 06, Mini scikit-learn (gói `minisk`)
- **Nhóm:** 10

| Họ và tên | MSSV | Phần phụ trách chính |
| --- | --- | --- |
| Đặng Phú Trí | 25122091 | Giao diện chung, Pipeline, lệnh chạy, tích hợp |
| Trương Nguyên Thắng | 25122056 | Kiểm tra dữ liệu, chia tập, tiền xử lý |
| Nguyễn Khánh Huy | 25122070 | Mô hình, chỉ số đánh giá, kiểm thử tích hợp |

## 1. Mô tả bài toán

Khi thử nhiều mô hình học máy trên cùng một bộ dữ liệu, người lập trình phải lặp lại các bước chuẩn hóa, huấn luyện, dự đoán và đo sai số. Nếu mỗi mô hình có cách gọi riêng, đổi mô hình kéo theo sửa lại cả chương trình. Tính thống kê chuẩn hóa trên toàn bộ dữ liệu, gồm cả tập kiểm tra, còn làm kết quả đánh giá sai lệch.

Nhóm xây dựng `minisk`, một thư viện học máy cổ điển nhỏ theo phong cách scikit-learn. Các mô hình dùng chung `fit` và `predict`, các bộ biến đổi đặc trưng dùng chung `fit` và `transform`. `Pipeline` ghép hai loại này lại và được gọi như một mô hình thông thường. Trọng tâm của đồ án là thiết kế hướng đối tượng, không phải độ chính xác của mô hình.

**Người dùng** gọi thư viện từ mã Python hoặc chạy ví dụ bằng `python -m minisk`.

**Đầu vào** gồm:

- Ma trận đặc trưng `X` dạng `(số mẫu, số đặc trưng)`, chứa số thực hữu hạn.
- Vectơ đích `y` dạng `(số mẫu,)` cho các mô hình học có giám sát. K-means không cần `y`.
- Tham số của mô hình, ví dụ `fit_intercept` của hồi quy tuyến tính.

**Đầu ra** gồm mô hình đã học, mảng dự đoán và chỉ số đánh giá. Dữ liệu rỗng, sai kích thước hoặc chứa NaN bị từ chối kèm thông báo lỗi.

**Giới hạn thư viện.** Nhóm dùng Python 3.12 trở lên. Phần lõi chỉ dùng thư viện chuẩn và NumPy. scikit-learn chỉ xuất hiện trong test và báo cáo để đối chiếu kết quả. Test dùng seed cố định, không cần mạng hay khóa API.

## 2. Chức năng và phân công

Tuần 1 là 20 đến 26/12/2026, tuần 2 là 27/12/2026 đến 02/01/2027, tuần 3 là 03 đến 09/01/2027. Tuần 2 và tuần 3 là ước tính, nhóm điều chỉnh theo lịch môn học.

| Chức năng | Mốc 1 (tuần 1) | Phần làm thêm sau mốc 1 | Tuần hoàn tất |
| --- | --- | --- | --- |
| F1. Bốn mô hình | Huy: hồi quy tuyến tính | Huy: kNN, Gaussian Naive Bayes. Thắng: K-means. Trí: kiểm tra giao diện chung | Tuần 2 |
| F2. Tiền xử lý | Thắng: `StandardScaler` | Thắng: `MinMaxScaler`, `LabelEncoder` | Tuần 2 |
| F3. Pipeline | Trí: ghép chuẩn hóa với hồi quy | Trí: nhiều bước, đổi mô hình cuối, thử với bộ phân loại | Tuần 2 |
| F4. Đánh giá | Thắng: chia train/test. Huy: MSE | Thắng: k-fold. Huy: accuracy, precision, recall | Tuần 3 |
| F5. Tham số | Trí: `get_params`, `set_params`. Huy: áp dụng cho hồi quy | Trí: mở rộng `get_params`, `set_params` và grid search cho mọi mô hình. Huy: thử các giá trị k của kNN | Tuần 3 |
| F6. Lưu và chạy | Thắng: bộ sáu mẫu. Trí: demo hồi quy | Trí: lưu và tải mô hình. Thắng: bộ Iris và một bộ hồi quy nhỏ. Huy: so dự đoán sau khi tải | Tuần 3 |
| F7. Đối chiếu | Huy: kết quả tính tay và sai số chấp nhận | Huy: so với scikit-learn trong test. Cả nhóm: giải thích khác biệt trong báo cáo | Tuần 3 |

Ở F1, đề bài cho chọn cây quyết định hoặc Naive Bayes. Nhóm chọn Gaussian Naive Bayes vì mô hình học bằng trung bình và phương sai theo từng lớp nên kiểm tra được bằng kết quả tính tay. Cây quyết định cần thêm đệ quy, tiêu chí chia nút và điều kiện dừng, khó kịp lịch ba tuần.

## 3. Ví dụ chạy và tiêu chí nghiệm thu

### Luồng ví dụ ở mốc 1

Lệnh `python -m minisk` dùng sáu mẫu theo quy luật `y = 2x + 1`. Cột đầu của `X` là `x`, cột thứ hai luôn bằng 7 để kiểm tra trường hợp phương sai bằng 0.

1. Chia theo thứ tự: 4 mẫu đầu để học, 2 mẫu cuối để kiểm tra.
2. `Pipeline.fit` học thống kê chuẩn hóa trên 4 mẫu học, rồi huấn luyện hồi quy.
3. `Pipeline.predict` dùng lại thống kê đó cho 2 mẫu kiểm tra, không học lại.
4. In số mẫu, hai giá trị dự đoán và MSE.

Kết quả cần đạt là dự đoán gần `[9, 11]`, MSE nhỏ hơn `1e-10` và mã thoát 0.

### Phạm vi hai mốc

| Mốc | Phạm vi | Điều kiện nghiệm thu kỹ thuật |
| --- | --- | --- |
| Mốc 1 | Các lớp lõi chạy được từ dữ liệu đến MSE. Có kế thừa, ABC, Protocol và unit test đầu tiên | Ví dụ trên chạy đúng. `ruff check .`, `mypy --strict src` và `pytest` đều đạt |
| Mốc 2 | Đủ F1 đến F7. Có mixin, exception riêng, context manager và ít nhất hai mẫu thiết kế | Ba lệnh trên đều đạt, độ bao phủ test từ 70% trở lên |

Các tiêu chí trên dùng để kiểm tra phần triển khai. Hồ sơ và tệp nộp của từng mốc theo yêu cầu của đề bài.

Mỗi người viết test cho phần mình phụ trách. Mỗi thay đổi đi qua một pull request và được một thành viên khác duyệt trước khi gộp.
