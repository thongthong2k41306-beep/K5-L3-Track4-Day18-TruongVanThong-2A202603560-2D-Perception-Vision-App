# TrashVision — phát hiện rác trong ảnh

## 1. Ý tưởng

TrashVision phát hiện vị trí và loại vật rác trong ảnh cho người vận hành điểm thu
gom nhỏ. App vẽ bounding box, đếm vật theo bảy lớp và cảnh báo khi thấy rác y tế hoặc
rác điện tử. Chỉ số mục tiêu là **mAP50 ≥ 0,70 trên test** sau khi chốt checkpoint và
confidence trên validation. App chỉ hỗ trợ kiểm kê, không dùng cho quyết định an toàn.

## 2. Dữ liệu (data card)

Dùng TrashNet++ detection tải từ repository của AbdullahAlNoman20, công bố theo
CC BY 4.0. Dataset có 1.833 ảnh train, 515 validation và 265 test, nhãn bounding box
YOLO cho bảy lớp. Không tự gán lớp hoặc vẽ box mới; script chỉ chuyển một polygon có
sẵn thành bounding box bao quanh để tương thích YOLOv5. Mười ba ảnh không có label
được giữ làm ảnh âm tính. Split lấy nguyên từ nguồn và test được giữ kín cho đến khi
chốt model trên validation. Nguồn, giới hạn và kiểm tra ghi tại `docs/DATA_CARD.md`.

## 3. Model và train

Fine-tune YOLOv5n pretrained cho object detection bảy lớp trên CPU, ảnh 320 × 320,
batch 16, 10 epoch, SGD và seed 0. Bản nano được chọn vì máy không có CUDA và cần
hoàn thành trong thời gian lab; kích thước 320 giảm thời gian nhưng vẫn giữ được vật
thể cỡ vừa. YOLOv5 tự lưu `best.pt` theo fitness validation. Log từng epoch nằm tại
`docs/train-log.csv`, đường cong tại `docs/train-curves.png` và trọng số cuối cùng tại
`models/final.pt`. Validation với confidence 0,20 đạt precision 0,661, recall 0,491,
mAP50 0,585 và mAP50-95 0,330. Ngưỡng 0,20 được chọn trước khi mở test để ưu tiên
recall cho cảnh báo E-waste và Medical Waste.

## 4. Đo trung thực

**Kết quả test: mAP50 = 0,525; mAP50-95 = 0,289; precision = 0,581; recall = 0,462.**
Phép đo cuối chạy đúng một lượt trên 265 ảnh, 677 vật thể, dùng `best.pt`, ảnh 320,
confidence 0,20 và IoU 0,60 đã khóa từ validation. Kết quả thấp hơn mục tiêu mAP50
0,70 và được giữ nguyên. Log tóm tắt ở `docs/test-metrics.txt`, confusion matrix ở
`docs/test-confusion-matrix.png`.

Ba lỗi bỏ sót thật, tức ảnh có nhãn nhưng model không xuất box ở ngưỡng đã khóa:

- `docs/errors/e-Waste-Management_jpg.rf.aeef0be90c5d8172d544ad19481a5fce.jpg`:
  bỏ sót vật lớp Metal gần chiếm toàn ảnh; nền và hình dáng khác mẫu lon kim loại phổ biến.

  ![Lỗi bỏ sót Metal](docs/errors/e-Waste-Management_jpg.rf.aeef0be90c5d8172d544ad19481a5fce.jpg)

- `docs/errors/suggested-3aCbLU3RaevHvXwH60Ck_jpg.rf.714a01f130185ce97781dac5d9cede7a.jpg`:
  bỏ sót Plastics nằm thấp trong ảnh; box thật dẹt và sát mép nên đặc trưng yếu.

  ![Lỗi bỏ sót Plastics](docs/errors/suggested-3aCbLU3RaevHvXwH60Ck_jpg.rf.714a01f130185ce97781dac5d9cede7a.jpg)

- `docs/errors/suggested-3X0vjv5mq5M2HjgziySb_jpg.rf.9c0f54569ec5e656a78c02c72f9e4e37.jpg`:
  bỏ sót Glass; đây cũng là lớp test yếu nhất với mAP50 0,331, có thể do phản chiếu và trong suốt.

  ![Lỗi bỏ sót Glass](docs/errors/suggested-3X0vjv5mq5M2HjgziySb_jpg.rf.9c0f54569ec5e656a78c02c72f9e4e37.jpg)

Giới hạn lớn là split lấy nguyên từ nguồn nhưng repository không cung cấp ID buổi chụp,
nên chưa chứng minh được các ảnh gần giống không nằm ở nhiều split.

## 5. App

App CLI tại `src/app.py` nhận một ảnh, chạy YOLOv5, lưu ảnh có bounding box, đếm tổng
số vật và số lượng theo lớp. Nếu phát hiện E-waste hoặc Medical Waste, app in cảnh báo
cần xử lý nguy hại thay vì chỉ vẽ box. Demo: `docs/demo/latest/` cho thấy app phát hiện
hai vật E-waste và bật cảnh báo tương ứng.

## 6. Thử nghiệm thêm (tuỳ chọn)

Không chạy baseline hoặc thay đổi cấu hình sau khi xem test. Cấu hình nhẹ được giữ cố
định nhằm bảo đảm phép so sánh validation và test không bị điều chỉnh theo test.

## 7. Hạn chế và bước tiếp

Model còn bỏ sót nhiều vật nhỏ, trong suốt, sát mép hoặc khác bối cảnh train; recall
test chỉ 0,462. Hai lớp Glass và Can đặc biệt yếu. Dataset tải sẵn cũng không đáp ứng
tốt tiêu chí tự thu thập dữ liệu của lab. Nếu có thêm một tuần, cần tự chụp và gán
nhãn ảnh ở điểm thu gom thật, chia theo buổi chụp, rà toàn bộ test, train lâu hơn trên
GPU và so sánh ảnh 320 với 640 chỉ bằng validation.

## 8. Cách chạy lại

Chạy từ gốc repo trên Windows với Python 3.10 trở lên. Dataset lớn không đưa vào Git;
clone đúng nguồn vào `data/trashnet-plus-plus`. Ngưỡng đã khóa nằm trong
`models/conf.txt` và trọng số đã có tại `models/final.pt`.

```powershell
git clone https://github.com/AbdullahAlNoman20/TrashNet.git data/trashnet-plus-plus
git clone https://github.com/ultralytics/yolov5.git
python -m pip install -r yolov5/requirements.txt
python scripts/prepare_yolov5_data.py
python yolov5/train.py --img 320 --batch 16 --epochs 10 --data config/trashnet-plus-plus.yaml --weights yolov5n.pt --device cpu --workers 0 --project runs/train --name trashvision
python src/app.py "duong-dan-den-anh.jpg"
python verify.py
```

Lệnh test cuối đã chạy một lần và không nên chạy lại để lựa chọn cấu hình. Nếu cần
tái lập phép đo độc lập, dùng `yolov5/val.py --task test` với đúng tham số ghi ở mục 4.
