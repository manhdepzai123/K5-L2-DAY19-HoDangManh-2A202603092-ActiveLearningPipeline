# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` – mô hình YOLO26n sử dụng trọng số được huấn luyện trước trên tập dữ liệu COCO. Giữ nguyên weight khởi tạo và cấu hình huấn luyện trong tất cả các vòng.

- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`):

  Bộ test gồm 30 ảnh với tổng cộng 95 bounding box.

  | Lớp | Số lượng box |
  |---|---:|
  | car | 78 |
  | truck | 8 |
  | pedestrian | 9 |
  | **Tổng cộng** | **95** |

  Bộ test đã được gán nhãn, duyệt đầy đủ, tạo mã SHA-256 và commit trước khi chạy baseline và huấn luyện. Bộ test được giữ cố định trong tất cả các vòng đánh giá.

- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Tôi sử dụng lệnh `python tools/al.py init --seed 42` để tạo danh sách 20 ảnh từ tập pool gồm 258 ảnh. Phương pháp này giúp phân bố ảnh trên nhiều đoạn ghi hình khác nhau, hạn chế các ảnh quá gần nhau về thời gian và tăng tính đa dạng của dữ liệu huấn luyện ban đầu.

  Sau khi gán nhãn, Round 0 có tổng cộng 47 box, gồm 35 car, 4 truck và 8 pedestrian.

- **Quy ước tôi tự thêm khi gán nhãn:** N/A – chưa ghi nhận quy ước bổ sung ngoài guideline chính thức. Áp dụng thống nhất các quy định sau:
  - Bounding box ôm sát phần nhìn thấy của đối tượng.
  - Không suy diễn phần đối tượng bị che khuất.
  - Chỉ gán đối tượng có chiều cao box từ 16 pixel trở lên trên ảnh gốc.
  - Phân biệt car và truck dựa trên đặc điểm và chức năng của phương tiện.
  - Không gán xe buýt, xe máy, xe đạp, biển báo và các đối tượng ngoài phạm vi guideline.

## 2. Kết quả từng phase

Bảng kết quả được lấy từ `results/summary.md` sau khi chạy lệnh `python tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.637 | 0.786 | 0.811 | 0.798 | 0.905 | 0.230 | 0.777 |
| round0 | 20 | 0.630 | 0.825 | 0.895 | 0.859 | 0.961 | 0.436 | 0.492 |
| round1 | 35 | 0.673 | 0.833 | 0.895 | 0.863 | 0.971 | 0.467 | 0.582 |
| round2 | 50 | 0.729 | 0.848 | 0.884 | 0.866 | 0.985 | 0.464 | 0.738 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Cấu hình huấn luyện:

| Tham số | Giá trị |
|---|---|
| Weight | yolo26n.pt |
| Epochs | 50 |
| Image size | 640 |
| Batch size | 8 |
| Freeze | 23 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Seed | 19 |

Nhận xét:

- Baseline đạt mAP50 = 0.637.
- Round 0 giảm nhẹ xuống 0.630, nhưng Precision, Recall và F1 đều được cải thiện.
- Round 1 đạt mAP50 = 0.673 sau khi bổ sung 15 ảnh được model lựa chọn.
- Round 2 đạt mAP50 = 0.729 với tổng cộng 50 ảnh huấn luyện.
- So với Baseline, model cuối cùng tăng khoảng 9,2 điểm phần trăm mAP50.

## 3. Từng vòng active learning

Số lượng ảnh được lấy từ `selections/roundN.txt`. Thống kê chỉnh sửa bounding box được lấy từ `labels/roundN.edits.json`.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 60 / 2 / 1 / 6 / 4 | `d19_086.jpg` – uncertainty = 0.9162. Ảnh có nhiều phương tiện đỗ sát nhau, các đối tượng nhỏ ở xa, một số vật thể bị che khuất và điều kiện ánh sáng không đồng đều. Đây có thể là nguyên nhân khiến model khó nhận diện chính xác. |
| round2 | 15/15 | 39 / 0 / 2 / 0 / 3 | `d19_032.jpg` – uncertainty = 0.6646. Ảnh có phương tiện ở nhiều khoảng cách khác nhau, người đi bộ trên vỉa hè và bóng cây trải dài trên đường. Các đối tượng nhỏ và độ tương phản thấp có thể khiến model không chắc chắn khi dự đoán. |

**Nhận xét Round 1:**

Model tạo 67 bounding box gợi ý. Sau khi kiểm tra, tôi giữ nguyên 60 box, chỉnh sửa 2 box, đổi lớp 1 box, bổ sung 6 box bị bỏ sót và xóa 4 box không phù hợp.

Tổng số box sau kiểm duyệt là 69. Toàn bộ 15 ảnh được lựa chọn đều đã được duyệt.

**Nhận xét Round 2:**

Model tạo 44 bounding box gợi ý. Sau khi kiểm tra, tôi giữ nguyên 39 box, đổi lớp 2 box và xóa 3 box. Không cần chỉnh kích thước hoặc bổ sung box mới.

Tổng số box sau kiểm duyệt là 41. Toàn bộ 15 ảnh được lựa chọn đều đã được duyệt.

Số thao tác chỉnh sửa giảm từ 13 ở Round 1 xuống 5 ở Round 2. Tuy nhiên, do hai vòng sử dụng các ảnh khác nhau, chưa thể khẳng định mức giảm này hoàn toàn do model được cải thiện.

Điểm bất định cao nhất trong danh sách ảnh được chọn cũng giảm từ 0.9162 xuống 0.6646. Kết quả này có thể chịu ảnh hưởng bởi việc những ảnh khó đã được lựa chọn ở vòng trước không còn nằm trong tập ứng viên của vòng tiếp theo.

Tổng hợp dữ liệu sau các vòng:

| Giai đoạn | Số ảnh | Số bounding box |
|---|---:|---:|
| Test | 30 | 95 |
| Round 0 | 20 | 47 |
| Round 1 | 15 | 69 |
| Round 2 | 15 | 41 |
| **Tổng dữ liệu train** | **50** | **157** |
| **Tổng toàn bộ** | **80** | **252** |

## 4. Phân tích

### So sánh model sau train với baseline COCO

Sau khi hoàn thành hai vòng Active Learning, model Round 2 đạt mAP50 = 0.729, cao hơn Baseline là 0.637.

| Chỉ số | Baseline | Round 2 | Thay đổi |
|---|---:|---:|---:|
| mAP50 | 0.637 | 0.729 | +0.092 |
| Precision | 0.786 | 0.848 | +0.062 |
| Recall | 0.811 | 0.884 | +0.073 |
| F1 | 0.798 | 0.866 | +0.068 |
| AP50 car | 0.905 | 0.985 | +0.080 |
| AP50 truck | 0.230 | 0.464 | +0.234 |
| AP50 pedestrian | 0.777 | 0.738 | -0.039 |

Kết quả cho thấy model cuối cùng có khả năng phát hiện tổng thể tốt hơn Baseline trên bộ test cố định.

Mặc dù mAP50 giảm nhẹ ở Round 0, chỉ số này tăng liên tục qua Round 1 và Round 2. Việc bổ sung thêm các ảnh có độ bất định cao và kiểm duyệt lại nhãn gợi ý đi kèm sự cải thiện kết quả huấn luyện.

### Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?

**Lớp cải thiện nhiều nhất: truck.**

AP50 của truck tăng từ 0.230 lên 0.464, tương đương tăng 23,4 điểm phần trăm so với Baseline. Tuy nhiên, truck vẫn là lớp có AP50 thấp nhất trong model cuối cùng.

Một nguyên nhân có thể là số lượng nhãn truck trong Round 0 còn ít, chỉ có 4 bounding box. Ngoài ra, các phương tiện chở hàng và phương tiện chuyên dụng có hình dạng đa dạng, dễ bị che khuất hoặc nhầm lẫn với car.

**Lớp có kết quả tốt nhất: car.**

AP50 của car tăng từ 0.905 lên 0.985. Đây là lớp có kết quả tốt nhất trong tất cả các vòng sau huấn luyện.

Một nguyên nhân có thể là lớp car có số lượng mẫu nhiều hơn trong tập huấn luyện ban đầu, giúp model học được nhiều đặc trưng của đối tượng.

**Lớp pedestrian:**

AP50 giảm từ 0.777 ở Baseline xuống 0.492 ở Round 0. Sau đó, chỉ số này tăng lên 0.582 ở Round 1 và 0.738 ở Round 2.

Mặc dù chưa vượt Baseline, kết quả phục hồi qua các vòng cho thấy khả năng nhận diện pedestrian được cải thiện so với Round 0. Những khó khăn có thể đến từ kích thước nhỏ của người đi bộ, điều kiện ánh sáng và số lượng mẫu huấn luyện còn hạn chế.

Kết quả chi tiết của model Round 2 tại ngưỡng confidence 0,25:

| Lớp | Ground Truth | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| car | 78 | 76 | 13 | 2 | 0.854 | 0.974 |
| truck | 8 | 2 | 0 | 6 | 1.000 | 0.250 |
| pedestrian | 9 | 6 | 2 | 3 | 0.750 | 0.667 |
| **Tổng** | **95** | **84** | **15** | **11** | **0.848** | **0.884** |

Đặc biệt, lớp truck đạt Precision = 1.0 nhưng Recall chỉ đạt 0.25. Điều này cho thấy model không tạo dự đoán truck sai tại ngưỡng đang xét nhưng vẫn bỏ sót 6 trong tổng số 8 đối tượng truck.

### Lỗi theo ID ảnh

**Ví dụ bỏ sót – False Negative (FN)**

- ID ảnh: `d19_272.jpg`.
- Model: Round 2.
- Lớp đối tượng: `truck`.
- Số lượng bỏ sót: 4.

Qua quan sát ảnh, có nhiều phương tiện đỗ sát nhau ở hai bên đường. Một số phương tiện lớn bị che khuất bởi các xe phía trước hoặc cây. Điều kiện bóng râm cũng làm giảm độ tương phản của đối tượng.

Giả thuyết nguyên nhân: model chưa học đủ đặc trưng của các loại xe tải và phương tiện chuyên dụng. Một số đối tượng có thể bị phân loại nhầm thành car hoặc có confidence thấp hơn ngưỡng 0,25.

**Ví dụ nhận nhầm – False Positive (FP)**

- ID ảnh: `d19_024.jpg`.
- Model: Round 2.
- Lớp dự đoán: `car`.
- Số lượng FP: 2.
- Confidence: 0.737 và 0.601.
- IoU khi đối chiếu với các nhãn cùng lớp chưa được ghép: 0.000 cho cả hai dự đoán.

Ảnh được ghi tại một ngã tư có nhiều phương tiện, bao gồm xe con, xe tải và xe van. Một số phương tiện có kích thước nhỏ hoặc nằm trong vùng bóng râm.

Giả thuyết nguyên nhân: model có thể phân loại nhầm phương tiện, tạo bounding box thừa hoặc dự đoán các đối tượng không phù hợp với tiêu chí gán nhãn. Cần đối chiếu trực tiếp tọa độ box dự đoán với ảnh gốc để xác nhận nguyên nhân chính xác.

Các trường hợp lỗi trên được xác định bằng cách đối chiếu `results/round2/test_predictions.csv` với `labels/test.xml`, sử dụng ngưỡng IoU = 0.5 và confidence = 0.25.

Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

### Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?

Ở Round 0, tôi sử dụng phương pháp chọn ảnh theo seed 42 để tạo tập dữ liệu ban đầu. Mục tiêu là có dữ liệu phân bố trên nhiều đoạn ghi hình và hạn chế các ảnh gần trùng nhau về thời gian.

Trong Round 1 và Round 2, model tự động lựa chọn những ảnh có độ bất định cao. Các ảnh tiêu biểu có đặc điểm như:

- Nhiều phương tiện đứng sát nhau.
- Đối tượng nhỏ hoặc ở xa camera.
- Đối tượng bị che khuất một phần.
- Điều kiện ánh sáng phức tạp, có bóng râm.
- Phương tiện có đặc điểm khó phân biệt giữa car và truck.

Active Learning giúp tập trung công sức kiểm duyệt vào những ảnh mà model chưa nhận diện chắc chắn. Đồng thời, việc sử dụng bounding box gợi ý giúp giảm số lượng box phải vẽ lại từ đầu.

Tuy nhiên, bài thực hành chưa có thí nghiệm đối chứng với phương pháp chọn ảnh ngẫu nhiên ở cùng ngân sách gán nhãn, nên chưa thể khẳng định Active Learning hiệu quả hơn phương pháp chọn ngẫu nhiên.

## 5. Giới hạn

### Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?

Bộ test chỉ gồm 30 ảnh từ ba đoạn ghi hình với tổng cộng 95 bounding box. Đây là tập dữ liệu có quy mô nhỏ và chưa đại diện đầy đủ cho các tình huống giao thông thực tế.

Số lượng đối tượng giữa các lớp không cân bằng:

- car: 78 đối tượng.
- truck: 8 đối tượng.
- pedestrian: 9 đối tượng.

Do số lượng truck và pedestrian còn ít, chỉ một vài dự đoán sai hoặc bỏ sót cũng có thể ảnh hưởng đáng kể đến kết quả đánh giá của từng lớp.

Ngoài ra, dữ liệu từ cùng một đoạn ghi có thể có bối cảnh và đối tượng tương tự nhau. Bộ test chưa bao quát đầy đủ các tình huống như giao thông ban đêm, thời tiết xấu, nhiều góc nhìn khác nhau hoặc mật độ giao thông cao.

Vì vậy, kết quả mAP50 = 0.729 chỉ phản ánh hiệu năng trên bộ test của bài lab. Chưa đủ cơ sở để khẳng định model có thể đạt kết quả tương tự khi triển khai trong mọi môi trường giao thông thực tế.

### Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?

Tôi dừng ở Round 2 vì đã hoàn thành đầy đủ các vòng bắt buộc theo yêu cầu của bài lab.

Tổng cộng tôi đã gán nhãn và kiểm duyệt 80 ảnh, bao gồm 30 ảnh test và 50 ảnh train. Model cuối cùng được sao chép từ `results/round2/model.pt` sang `models/final.pt`.

Nếu có thêm hai giờ, tôi sẽ thực hiện các công việc sau:

- Tiếp tục Round 3 bằng danh sách ảnh do model lựa chọn.
- Phân tích kỹ các trường hợp model bỏ sót truck và pedestrian.
- Kiểm tra những tình huống có vật thể nhỏ, che khuất và ánh sáng yếu.
- Thực hiện thí nghiệm đối chứng giữa Active Learning và chọn ảnh ngẫu nhiên với cùng số lượng ảnh huấn luyện.
- Đánh giá model trên một bộ dữ liệu độc lập có nhiều tình huống giao thông đa dạng hơn, đồng thời giữ nguyên bộ test đã chốt của bài lab.

Qua bài thực hành, tôi hiểu được quy trình Active Learning, cách lựa chọn dữ liệu dựa trên độ bất định của model, cách kiểm duyệt nhãn gợi ý và cách đánh giá hiệu quả mô hình qua từng vòng.

Kết quả cuối cùng đạt mAP50 = 0.729, Precision = 0.848, Recall = 0.884 và F1 = 0.866. So với Baseline, mAP50 tăng khoảng 9,2 điểm phần trăm. Kết quả cho thấy việc bổ sung dữ liệu qua các vòng Active Learning là một hướng tiếp cận hữu ích trong quá trình phát triển mô hình phát hiện đối tượng.