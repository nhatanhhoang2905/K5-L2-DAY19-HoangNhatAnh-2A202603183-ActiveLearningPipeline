# Báo cáo Day 19 · Active learning

Tôi hoàn thành bộ test 30 ảnh, vòng 0 với 20 ảnh và hai vòng active learning, mỗi vòng thêm 15 ảnh. Model cuối được train trên 50 ảnh pool. Các phase được đo trên cùng bộ test đã chốt.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` pretrained COCO. Tôi giữ cùng weight cho cả ba vòng; mỗi vòng train lại từ weight này trên toàn bộ nhãn đã tích lũy, không fine-tune nối tiếp từ checkpoint vòng trước. Cấu hình giữ nguyên: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, optimizer AdamW, `lr0=0.001`, seed train 19. Kết quả ghi nhận Ultralytics 8.4.215 và PyTorch 2.14.1+cu130. Các lượt train chạy trên Colab.
- **Bộ test:** 30 ảnh, mỗi đoạn R04, R05 và R06 có 10 ảnh. Tổng 102 box: **85 `car`, 8 `truck`, 9 `pedestrian`**. Tôi tự gán và duyệt đủ 30 ảnh, chốt test tại commit `c55f1ce` trước khi train. SHA-256 của nhãn test giống nhau trong cả bốn phase; không đưa ảnh test vào train.
- **Cách chọn vòng 0:** dùng `al.py init --seed 42`, giữ danh sách 20 ảnh do công cụ gợi ý. Danh sách trải trên cả bảy đoạn pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 có 2 ảnh. Hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Cách này giúp bộ train đầu có nhiều đoạn ghi hình và hạn chế chọn các frame quá sát nhau, chưa phụ thuộc dự đoán của model.
- **Quy ước tôi tự thêm khi gán nhãn:** không thêm quy ước ngoài [guideline](docs/GUIDELINE.md). Tôi áp dụng thống nhất ngưỡng chiều cao 16 px trên ảnh gốc 480 × 300, pickup thùng thấp là `car`, pickup lắp thùng chuyên dụng cao hơn cabin là `truck`, bỏ xe buýt và rơ-moóc. Ví dụ, `d19_139.jpg` được duyệt với 0 box; ở vòng 2, `d19_173.jpg` được sửa từ `car` thành `truck` vì có thùng chuyên dụng cao hơn cabin.

| Lô train | Số ảnh đã duyệt | car | truck | pedestrian | Tổng box |
|---|---:|---:|---:|---:|---:|
| round0 | 20 | 38 | 3 | 7 | 48 |
| round1 | 15 | 61 | 3 | 3 | 67 |
| round2 | 15 | 45 | 2 | 2 | 49 |
| Tổng | 50 | 144 | 8 | 12 | 164 |

## 2. Kết quả từng phase

Bảng lấy từ [results/summary.md](results/summary.md), do `tools/al.py summary` tạo:

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.616 | 0.796 | 0.765 | 0.780 | 0.852 | 0.132 | 0.864 |
| round0 | 20 | 0.645 | 0.888 | 0.775 | 0.827 | 0.892 | 0.411 | 0.632 |
| round1 | 35 | 0.704 | 0.837 | 0.853 | 0.845 | 0.915 | 0.487 | 0.712 |
| round2 | 50 | 0.693 | 0.824 | 0.824 | 0.824 | 0.910 | 0.429 | 0.739 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Precision, Recall, F1 và TP/FP/FN dùng confidence từ 0,25; AP50 còn tính các dự đoán yếu hơn mà bước predict lấy ở ngưỡng 0,001. `test_predictions.csv` và `preview.jpg` chỉ hiện dự đoán từ 0,25, nên không dùng riêng các tệp này để tính lại AP50.

## 3. Từng vòng active learning

Tôi dùng nguyên danh sách model chọn và đã duyệt đủ cả hai vòng. Số chỉnh sửa lấy từ [round1.edits.json](labels/round1.edits.json) và [round2.edits.json](labels/round2.edits.json).

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 49 / 10 / 0 / 8 / 9 | `d19_029.jpg`, uncertainty 0,9305: prelabel có hai box gần trùng cho cùng xe phía xa, một `car` và một `truck`. Tôi xóa box `car` trùng, giữ một box. Xe nhỏ và bị che một phần có thể làm model khó phân biệt lớp. |
| round2 | 15/15 | 39 / 6 / 1 / 3 / 5 | `d19_153.jpg`, uncertainty 0,7978: cảnh giao lộ có nhiều xe, xe nhỏ phía xa và người bên phải. Tôi giữ 5, chỉnh 1, thêm 1, xóa 1 box ở ảnh này. Các vật nhỏ và nhiều vật xuất hiện cùng lúc có thể làm dự đoán kém chắc chắn. |

Điểm của ảnh round1 lấy từ [scores của round0](results/round0/scores.csv); điểm của ảnh round2 lấy từ [scores của round1](results/round1/scores.csv). Đây là điểm bất định của cả ảnh, không phải confidence của riêng một box. Nguyên nhân model phân vân ở bảng là giả thuyết từ ảnh và prelabel.

Khi soát, tôi kiểm cả vật bị sót bên ngoài các box có sẵn. Trường hợp đổi lớp ở round2 là `d19_173.jpg`: pickup có thùng kín cao hơn cabin được sửa thành `truck`. Các số giữ/chỉnh/đổi lớp/thêm/xóa là kết quả so khớp box của công cụ, không phải số thao tác chuột.

## 4. Phân tích

**So sánh với baseline COCO.** mAP50 của round2 là 0,6929, cao hơn baseline 0,6163 khoảng **7,66 điểm phần trăm**. AP50 `car` tăng 5,75 điểm phần trăm; `truck` tăng 29,72 điểm phần trăm; `pedestrian` giảm 12,48 điểm phần trăm. Các mức chênh được tính từ JSON đầy đủ trước khi làm tròn bảng.

`Truck` cải thiện nhiều nhất so với baseline nhưng vẫn có AP50 thấp nhất ở round2, đạt 0,4294. `Car` đạt cao nhất, 0,9100. `Pedestrian` tăng từ 0,7115 ở round1 lên 0,7394 ở round2 nhưng chưa đạt baseline 0,8642. Ở confidence 0,25, round2 bỏ sót 4/9 người, trong khi baseline bỏ sót 2/9.

Tập train có 144 box `car` nhưng chỉ 8 `truck` và 12 `pedestrian`. Tôi cho rằng số mẫu ít và mất cân bằng, các vật nhỏ hoặc bị che, cùng việc chỉ train đầu phát hiện có thể ảnh hưởng kết quả theo lớp. Đây là các giả thuyết; bài này chưa có thí nghiệm tách riêng ảnh hưởng của từng yếu tố.

**Vì sao vẫn giữ kết quả round2.** Round1 đạt mAP50 cao nhất, 0,7043. Thêm 15 ảnh ở round2 làm mAP50 giảm **1,14 điểm phần trăm**: AP50 `car` giảm 0,45, `truck` giảm 5,73, còn `pedestrian` tăng 2,78 điểm phần trăm. Ở ngưỡng confidence 0,25, tổng TP/FP/FN đổi từ **87/17/15** thành **84/18/18**. Riêng `truck`, TP vẫn là 3 nhưng FP tăng từ 1 lên 4. Như vậy thêm ảnh không cải thiện đồng đều các lớp. Tôi giữ nguyên số liệu và dùng `models/final.pt` từ round2 theo yêu cầu lấy model của vòng cuối đã train, không chọn model theo điểm test cao nhất.

**Lỗi theo ID ảnh ở round2.** Đối chiếu [nhãn test](labels/test.xml), [dự đoán round2](results/round2/test_predictions.csv) và ảnh gốc:

| Loại lỗi | ID ảnh và bằng chứng | Giả thuyết |
|---|---|---|
| Bỏ sót (FN) | [d19_035.jpg](data/test/images/d19_035.jpg): nhãn test có một `car` tại `(184, 149, 204, 165)`, cao đúng 16 px. CSV round2 không có dự đoán nào cho ảnh này ở confidence từ 0,25. | Xe ở xa, kích thước sát ngưỡng tối thiểu nên ít chi tiết; model có thể không phát hiện hoặc confidence chưa đủ 0,25. CSV không cho biết các dự đoán dưới ngưỡng này. |
| Nhận thừa do định vị (FP) | [d19_280.jpg](data/test/images/d19_280.jpg): dự đoán `car` phía phải có confidence 0,4066, box `(365,1; 135,0; 402,4; 162,3)`. Box test tương ứng là `(368, 132, 423, 165)`. IoU tính từ tọa độ CSV xấp xỉ **0,496**, dưới 0,50 nên dự đoán bị tính FP, đồng thời box test đó bị tính FN. | Box dự đoán hẹp hơn box test, nhất là cạnh phải. Xe bị che một phần và các xe đỗ sát nhau có thể khiến model chỉ bao được một phần vật. Đây là lỗi định vị theo bộ test đã chốt. |

**Ảnh model chọn so với vòng 0.** Vòng 0 dùng seed 42 để trải đều bảy đoạn ghi, chưa dựa vào độ tin cậy. Các vòng sau ưu tiên điểm bất định, lọc ảnh quá gần nhau hoặc gần trùng. Chẳng hạn round1 tập trung 5 ảnh ở R07 và 4 ảnh ở R03, chỉ bao phủ 5 đoạn; round2 lại có ảnh từ cả 7 đoạn. Model vì thế chọn theo dự đoán hiện tại thay vì giữ phân bố đều giữa các đoạn. Prelabel giúp giảm phần vẽ lại, nhưng vẫn cần kiểm thủ công: tôi đã thêm 8, xóa 9 box ở round1 và thêm 3, xóa 5 box ở round2.

## 5. Giới hạn

Bộ test chỉ có 30 ảnh từ ba đoạn ghi đường phố, cùng độ phân giải 480 × 300. Kết quả này chưa đại diện cho các điều kiện khác như trời mưa, ban đêm hoặc góc camera khác. Test có 85 box `car` nhưng chỉ 8 `truck` và 9 `pedestrian`, nên một vài dự đoán đúng hoặc sai có thể làm chỉ số của hai lớp ít mẫu thay đổi đáng kể. Nhãn do tôi gán cũng có thể còn sai sót; mọi kết quả đều được hiểu theo bộ test đã chốt và tôi không sửa bộ test sau khi xem điểm.

Mỗi vòng chỉ chạy một lần với seed train 19. Chưa có các lần chạy lặp hoặc khoảng tin cậy để kết luận mức giảm ở round2 có ổn định hay không. Ngoài ra, bài chưa có nhánh chọn ngẫu nhiên với cùng ngân sách ảnh ở từng vòng, nên chưa thể kết luận active learning tốt hơn chọn ngẫu nhiên chỉ từ bảng này.

Tôi dừng ở **round2** sau khi hoàn thành hai vòng active learning bắt buộc và 50 ảnh train. Round3 chưa gán hoặc train; tôi giữ danh sách 15 ảnh và prelabel do round2 sinh ra. Nếu có thêm hai giờ, tôi sẽ rà sâu các lỗi `truck`/`pedestrian`, duyệt lô round3 model đã chọn và đánh giá thêm một vòng với cùng cấu hình. Nếu thiết kế thí nghiệm tiếp, tôi sẽ thêm nhánh chọn ngẫu nhiên cùng ngân sách và các lần chạy lặp; việc soát lại test cần thuộc một phiên bản đánh giá riêng, không thay nhãn của phép so sánh hiện tại.
