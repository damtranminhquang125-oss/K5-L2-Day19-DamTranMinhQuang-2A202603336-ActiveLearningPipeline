# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`.
- **Bộ test:** 30 ảnh, gồm 71 box `car`, 11 box `truck` và 10 box `pedestrian` (92 box tổng cộng).
- **Chọn 20 ảnh vòng 0:** Danh sách trong `selections/round0.txt` gồm `d19_002`, `d19_007`, `d19_028`, `d19_039`, `d19_047`, `d19_056`, `d19_064`, `d19_116`, `d19_137`, `d19_155`, `d19_156`, `d19_165`, `d19_180`, `d19_195`, `d19_197`, `d19_234`, `d19_235`, `d19_247`, `d19_249`, `d19_278` (đuôi `.jpg`). Công cụ `init` gợi ý ảnh trải đều giữa các đoạn ghi và tránh các ảnh quá gần nhau.
- **Quy ước tự thêm khi gán nhãn:** Các car bị che 80% nhưng vẫn đủ nhận biết thì vẫn gán nhãn.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.813 | 0.806 | 0.859 | 0.832 | 0.924 | 0.823 | 0.692 |
| round0 | 20 | 0.805 | 0.864 | 0.826 | 0.844 | 0.960 | 0.817 | 0.637 |
| round1 | 35 | 0.822 | 0.821 | 0.848 | 0.834 | 0.900 | 0.810 | 0.756 |
| round2 | 50 | 0.834 | 0.804 | 0.891 | 0.845 | 0.923 | 0.798 | 0.779 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 39 / 18 / 2 / 7 / 11 | `d19_129.jpg` (uncertainty 0.9555) và `d19_207.jpg` (0.9511). Điểm được tính từ độ tin cậy của các box; điểm cao nghĩa là các dự đoán nổi bật có confidence gần 0,5. |
| round2 | 15/15 | 25 / 8 / 4 / 2 / 5 | `d19_127.jpg` (0.7979) và `d19_238.jpg` (0.7828); confidence của các box khiến điểm bất định cao theo cùng cách tính. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0.813 lên 0.834 ở round2 (+0.021), nhưng không tăng đều: round0 giảm còn 0.805 rồi round1 tăng lên 0.822.
- **Theo lớp (baseline → round2):**
  - `car`: 0.924 → 0.923 (−0.001), gần như không đổi.
  - `truck`: 0.823 → 0.798 (−0.025), giảm nhiều nhất.
  - `pedestrian`: 0.692 → 0.779 (+0.087), cải thiện nhiều nhất.
- Test chỉ có 10 pedestrian và 11 truck, ít hơn đáng kể so với 71 car. Kết quả cho thấy model round2 cải thiện pedestrian nhưng truck giảm; với số mẫu nhỏ, biến động theo lớp có thể lớn. Đây là quan sát từ metrics, không đủ để kết luận nguyên nhân nhân quả.
- **Ví dụ bỏ sót:** `d19_042.jpg` có nhãn pedestrian tại x=369–379, y=132–164 trong `labels/test.xml`, nhưng không có dự đoán pedestrian tương ứng trong `results/round2/test_predictions.csv`. Box chỉ rộng 10 px; giả thuyết là người nhỏ, ở xa nên khó nhận diện.
- **Ví dụ nhận nhầm:** `d19_084.jpg` có dự đoán pedestrian confidence 0.2512 tại x=387.5–399.8, y=136.8–163.4, trong khi nhãn test của ảnh chỉ có car. Đây là FP; confidence sát ngưỡng hiển thị 0.25, có thể do vùng nhỏ gần mép ảnh trông giống người. Đây là giả thuyết cần kiểm tra trực quan.
- **Khác biệt chọn ảnh:** Vòng 0 dùng danh sách gợi ý trải đều giữa các đoạn ghi và tránh ảnh gần nhau. Từ vòng 1, pipeline xếp hạng ảnh theo uncertainty (trung bình độ bất định của tối đa ba box; confidence càng gần 0,5 thì điểm càng cao), đồng thời tránh ảnh quá gần hoặc gần như trùng hình. Vì vậy các vòng sau tập trung vào ảnh có dự đoán thiếu chắc chắn thay vì lấy mẫu trải đều như vòng 0.

## 5. Giới hạn

- Bộ test 30 ảnh lấy từ ba đoạn ghi là một mẫu nhỏ và các ảnh trong cùng đoạn có thể tương quan. Vì vậy mAP có thể không đại diện cho video, điều kiện ánh sáng, góc nhìn hoặc mật độ giao thông khác; các lớp truck và pedestrian cũng có ít box test.
- Tôi hoàn tất đến round2. Tôi thấy mô hình đã đủ tốt rồi.
