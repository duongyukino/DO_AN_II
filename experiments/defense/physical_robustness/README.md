# Đánh giá độ bền vật lý của ảnh X-quang

Thư mục này dành cho đánh giá phòng vệ dưới biến thiên thu nhận ảnh bằng mẫu thử vô hại và quy trình được phê duyệt. Không dùng để thiết kế/tối ưu vật thể hoặc cách bố trí nhằm làm hệ thống bỏ sót vật bị cấm.

## Nội dung

- `protocol.md`: template ghi mục tiêu, thiết bị, tập mẫu, điều kiện chụp và quy trình gán nhãn.
- `manifests/`: danh sách mẫu thử và metadata; không lưu dữ liệu nhạy cảm nếu không được phép.
- `metrics/`: kết quả đã tổng hợp, mỗi tệp phải ghi rõ model/checkpoint, split và điều kiện đánh giá.
- `figures/`: biểu đồ/ảnh minh họa đã được duyệt để chia sẻ.

Chỉ so sánh các lượt chụp cùng tập mẫu, split và nhãn. Với detector, báo cáo mAP/recall và false-negative rate; với classifier, báo cáo accuracy, balanced accuracy và confusion matrix. Không gộp hai loại metric.
