"""TV1 · A12. Cách hiển thị chung cho các bộ biến đổi không có tham số."""


class ReprMixin:
    """Hiển thị tên lớp mà không in dữ liệu đã học."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"