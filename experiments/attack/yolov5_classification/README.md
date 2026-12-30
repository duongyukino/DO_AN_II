# Nhánh YOLO classification

Đây là pipeline `advlab_examples/` dùng loader OPIXray riêng và mô hình YOLO classification. Checkpoint/metadata nằm ở `../../artifacts/checkpoints/attack/yolov5_classification/`; trọng số pretrained nằm ở `../../assets/pretrained/`.

- `metrics/`: báo cáo attack, clean accuracy, per-class và runtime.
- `figures/examples/`: ảnh minh họa được lưu bởi script đánh giá.

Checkpoint metadata hiện ghi `yolov5n-cls`, tức classifier. Nếu thêm YOLO object detector, tạo pipeline, thư mục kết quả và metric detection riêng; không nhập chung với báo cáo classification.
