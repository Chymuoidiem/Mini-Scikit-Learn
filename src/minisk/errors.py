"""TV2 · B10. Hệ thống ngoại lệ dùng chung cho gói minisk."""


class MiniSKError(Exception):
    """Ngoại lệ gốc của thư viện minisk."""


class InvalidDataError(MiniSKError, ValueError):
    """Dữ liệu đầu vào hoặc tham số không hợp lệ."""


class NotFittedError(MiniSKError, RuntimeError):
    """Gọi predict/transform hoặc lưu mô hình trước khi fit thành công."""
