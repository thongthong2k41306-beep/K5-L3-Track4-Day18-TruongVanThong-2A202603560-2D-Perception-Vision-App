# Data card — TrashNet++ detection

- Nguồn: <https://github.com/AbdullahAlNoman20/TrashNet>
- Phiên bản tải: nhánh `main`, clone trực tiếp từ repository công khai.
- License được tác giả công bố: CC BY 4.0.
- Định dạng: ảnh 640 × 640 và nhãn YOLO chuẩn hóa.
- Lớp: Cable, E-waste, Glass, Medical Waste, Metal, Plastics và Can.
- Split do nguồn cung cấp: 1.833 ảnh train, 515 ảnh validation, 265 ảnh test.

Trong repository có 1.825 label train, 515 label validation và 260 label test. Mười
ba ảnh có hậu tố ` - Copy.jpg` không có file nhãn tương ứng; YOLO hiểu chúng là ảnh
âm tính không có vật thể. Một dòng nhãn lớp Plastics được nguồn lưu dưới dạng polygon
YOLO; `scripts/prepare_yolov5_data.py` đổi polygon đó thành bounding box bao quanh để
tất cả dòng nhãn đúng năm trường YOLOv5. Script không tự chọn lớp và không vẽ nhãn
mới. Tập test không được dùng để chọn checkpoint, augmentation hay confidence.

Chạy kiểm tra và chuẩn hóa:

```powershell
python scripts/prepare_yolov5_data.py
```

