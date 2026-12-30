# Tấn Công Đối Kháng Vật Lý và Phòng Thủ Thời Gian Thực cho Hệ Thống Soi Chiếu An Ninh X-quang (OPIXray)

> **Đồ án II** — Hà Văn Dương | Toán-Tin 03 - K68, Đại học Bách khoa Hà Nội (HUST)  
> Repository mã nguồn và kết quả thực nghiệm đánh giá tính bền vững đối kháng vật lý trên tập dữ liệu soi chiếu hành lý X-quang **OPIXray** (5 lớp vật cấm, 1.776 ảnh kiểm thử).

---

## 1. Tổng quan bài toán & Đóng góp chính

Các mô hình phát hiện vật thể đơn lẻ trên ảnh X-quang (như `YOLOv8s`) dễ bị đánh lừa bỏ sót vũ khí bởi các vật cản kim loại nhỏ đặt xung quanh. Dự án xây dựng trọn bộ quy trình tấn công vật lý khả thi và kiến trúc phòng thủ đạt chuẩn triển khai thời gian thực ($\ge 10\text{ FPS}$):

* **Mô hình tấn công vật lý khóa vùng hành lý (`phys_adv/baggage_mask.py`, `phys_adv/eot_pgd.py`):** Tối ưu hóa vật cản kim loại (`bezier_wire`, `stick`, vật liệu `iron_heavy_metal` theo định luật suy giảm Beer–Lambert) thỏa mãn đồng thời 4 ràng buộc: diện tích $\le 1{,}2\%$ khung hình, không che khuất hộp nhãn vật cấm (GT), chịu nhiễu biến đổi EOT, và **nằm gọn 100% bên trong đường viền hành lý được soi chiếu (0,00% tràn ra nền trắng)**.
* **Phòng thủ đa kiến trúc & đa miền vật lý (`phys_adv/defense/`):** Kết hợp đa dạng kiến trúc (`YOLOv8s` CNN + `RT-DETR-L` Transformer) với các phép biến đổi miền vật lý khả vi (`Haar Wavelet Denoise`, `Log Beer–Lambert Attenuation`), đồng thời đề xuất luật hợp nhất **`Calibrated OR-rule`** khắc phục lỗi pha loãng độ tự tin của WBF và kiểm soát báo động giả (Precision).
* **Phát hiện tấn công không cần huấn luyện thêm (Zero-Training Detection):** Tận dụng độ bất đồng dự đoán chéo giữa các nhánh (Cross-Model Disagreement) để gắn cờ cảnh báo hành lý bị can thiệp (`AUROC` lên tới **0,815**).

![Minh họa tấn công vật lý khóa trong vùng hành lý](artifacts/presentation_kit/fig1_significance_attack_failure.png)

---

## 2. Cấu trúc thư mục

```text
DO_AN_II/
├── phys_adv/
│   ├── baggage_mask.py            # Tách đường viền hành lý, co biên & hàm phạt khả vi ngoài túi
│   ├── constraints.py             # Ràng buộc hình học, diện tích <= 1.2%, bảng màu Beer–Lambert
│   ├── renderer.py                # Bộ kết xuất X-quang khả vi 2.5D & EOT jitter
│   ├── eot_pgd.py                 # Tấn công vật lý EOT-PGD khóa 0% tràn nền trắng
│   ├── detectors.py               # Adapter thống nhất cho YOLOv8s, RT-DETR-L, Faster R-CNN
│   └── defense/
│       ├── transforms.py          # Biến đổi Haar Wavelet & Log Attenuation (Beer–Lambert)
│       ├── fusion.py              # Luật hợp nhất WBF, OR-rule & tính Disagreement Score
│       ├── ensemble.py            # TransformedDetectorAdapter & DefenseEnsembleAdapter
│       └── pres_utils.py          # CalibratedDefenseEnsembleAdapter, ROC/AUROC & Per-class AP
├── scripts/
│   ├── prepare_opixray_dataset.py # Chuẩn hóa dữ liệu OPIXray sang định dạng YOLO
│   ├── train_ultralytics.py       # Huấn luyện YOLOv8s / RT-DETR-L
│   ├── train_multiview_defense.py # Huấn luyện nhánh miền Wavelet & Log Beer–Lambert
│   ├── gen_pres_visuals.py        # Xuất 4 hình định tính & ROC (fig1, fig2a, fig2b, fig2c)
│   ├── eval_full_1776_clean.py    # Đánh giá sạch toàn tập 1.776 ảnh + AP từng lớp (fig3a)
│   ├── eval_defense_synced_baggage.py # Benchmark đồng bộ 3 giai đoạn (Baseline + 11 cấu hình)
│   └── eval_stress_test.py        # Stress Test Adaptive 4x (50s x 2r) & cross-shape stick (fig3b)
├── data/processed/palettes/       # Hệ số suy giảm tia X tham chiếu theo vật liệu
└── artifacts/presentation_kit/    # Toàn bộ kết quả CSV, bảng LaTeX và 7 biểu đồ chuẩn báo cáo