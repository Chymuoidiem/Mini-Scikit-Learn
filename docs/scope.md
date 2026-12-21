# Phạm vi đề tài: Mini scikit-learn

Đề tài 06, mốc 1. Tài liệu này chốt bảy chức năng của gói `minisk`, người
phụ trách, tuần dự kiến hoàn tất và phần phải chạy được ở mốc 1.

## Người dùng và kết quả

Người dùng là lập trình viên Python muốn thử các mô hình trên cùng dữ liệu.
Họ gọi thư viện qua mã Python hoặc chạy ví dụ bằng `python -m minisk`.
Kết quả gồm mô hình đã học, mảng dự đoán và chỉ số đánh giá.

## Bảy chức năng

Tuần 1 là 20 đến 26/12/2026, tuần 2 là 27/12 đến 02/01, tuần 3 là 03 đến
09/01/2027. Tuần 2 và 3 là ước tính, nhóm điều chỉnh theo lịch môn học.

| Chức năng | Chạy ở mốc 1 (tuần 1) | Hoàn tất | Phần làm thêm sau mốc 1 |
| --- | --- | --- | --- |
| F1 Mô hình | Huy: `LinearRegression`, kiểm tra hệ số | Tuần 2 | Huy: kNN và Gaussian Naive Bayes. Thắng: K-means. Trí: kiểm tra giao diện chung |
| F2 Tiền xử lý | Thắng: `StandardScaler`, kể cả cột có phương sai bằng 0 | Tuần 2 | Thắng: `MinMaxScaler`, `LabelEncoder`. Mã hóa y riêng, không đưa nhãn vào X |
| F3 Pipeline | Trí: ghép chuẩn hóa với hồi quy, gọi `fit`, `predict` | Tuần 2 | Trí: nhiều bước, đổi mô hình cuối, thử với bộ phân loại |
| F4 Đánh giá | Thắng: `train_test_split`. Huy: `mean_squared_error` | Tuần 3 | Thắng: k-fold. Huy: accuracy, precision, recall trên cùng các tập con |
| F5 Tham số | Trí: `get_params`, `set_params`. Huy: áp dụng cho hồi quy | Tuần 3 | Trí: grid search cho mọi mô hình. Huy: thử các giá trị k |
| F6 Lưu và chạy | Thắng: sáu mẫu dữ liệu. Trí: demo hồi quy | Tuần 3 | Trí: lưu và đọc mô hình. Thắng: Iris và bộ hồi quy cục bộ. Huy: so dự đoán sau khi tải |
| F7 Đối chiếu | Huy: mẫu, kết quả tính tay và sai số chấp nhận | Tuần 3 | Huy: so với scikit-learn trong test. Cả nhóm giải thích khác biệt trong báo cáo |

## Điều kiện đạt ở mốc 1

Lệnh `python -m minisk` đọc sáu mẫu, học trên 4 mẫu đầu, dự đoán 2 mẫu cuối
và in số mẫu, hai giá trị dự đoán gần `[9, 11]` cùng MSE nhỏ hơn 1e-10.
Lệnh kết thúc với mã 0. `ruff check .`, `mypy --strict src` và `pytest` đều đạt.

Cột "Chạy ở mốc 1" mô tả các chức năng cần triển khai. Hồ sơ và tệp nộp Mốc 1 vẫn theo yêu cầu của đề bài.

## Chọn Naive Bayes thay decision tree

Đề bài cho chọn decision tree hoặc Naive Bayes. Nhóm chọn Gaussian Naive
Bayes. Mô hình học bằng trung bình và phương sai theo từng lớp, dùng được
`fit`, `predict` như các mô hình khác và kiểm tra được bằng kết quả tính tay.
Decision tree cần đệ quy, tiêu chí chia nút và điều kiện dừng, tốn thời gian
hơn so với lịch ba tuần.
