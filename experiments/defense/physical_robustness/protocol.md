# Protocol template: robustness dưới biến thiên thu nhận ảnh

## Mục tiêu phòng vệ

Mô tả câu hỏi về độ bền của hệ thống. Phạm vi là các thay đổi thu nhận ảnh thông thường trên mẫu thử vô hại; không tối ưu vật thể hoặc cách đặt vật để né phát hiện.

## Thiết bị và quyền sử dụng

- Cơ sở/phòng thử nghiệm:
- Thiết bị soi chiếu và phiên bản:
- Người phụ trách/phê duyệt:
- Ngày thu thập:

## Mẫu và dữ liệu

- Mã mẫu thử vô hại:
- Nhãn chuẩn và cách xác minh:
- Số lượt chụp:
- Quy tắc chia train/validation/test:
- Vị trí manifest: `manifests/`

## Điều kiện thu nhận

Ghi các điều kiện vận hành thông thường đã được phê duyệt, thiết lập chụp và quy tắc giữ cố định chúng giữa các lượt. Không ghi hoặc tối ưu quy trình nhằm che giấu vật bị cấm.

## Mô hình và đánh giá

- Loại tác vụ: classification / object detection
- Kiến trúc và checkpoint:
- Tiền xử lý/defense:
- Metric chính:
- Metric phụ:
- Seed và phiên bản thư viện:

## Lưu kết quả

Lưu bảng tổng hợp vào `metrics/`, hình đã duyệt vào `figures/`, và mô tả mọi mẫu bị loại hoặc dữ liệu thiếu. Không đưa ảnh nhận dạng cá nhân hoặc thông tin vận hành nhạy cảm vào báo cáo công khai.
