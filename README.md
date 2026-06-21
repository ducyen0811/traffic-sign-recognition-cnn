# Nhận dạng biển báo giao thông

Chương trình huấn luyện CNN để nhận dạng 43 lớp GTSRB và các lớp biển báo tùy chỉnh.
Chương trình có augmentation, ngưỡng `Unknown`, biểu đồ huấn luyện và chế độ chọn ảnh trực quan.

## Cài đặt

Nên dùng Python 3.10–3.12 trong môi trường ảo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Dự đoán ảnh — cách dễ nhất

Mở `trafficsign.py` và bấm **Run** trong VS Code, hoặc chạy lệnh ngắn:

```powershell
python trafficsign.py
```

Một cửa sổ sẽ xuất hiện để chọn ảnh. Sau khi chọn, chương trình hiển thị ba kết quả có
xác suất cao nhất. Nếu độ tin cậy dưới 60%, kết quả được đánh dấu là `Unknown`.

Nhấn một phím trong cửa sổ ảnh để đóng kết quả.

## Huấn luyện

### Thêm dữ liệu biển báo Việt Nam

`archive.zip` là dữ liệu YOLO. Chuyển bounding box thành ảnh crop và gộp với
GTSRB bằng lệnh:

```powershell
python import_vietnam_dataset.py archive.zip gtsrb
```

Lớp `No right turn` của Việt Nam được gộp vào lớp 43; các lớp Việt Nam còn lại
được thêm sau GTSRB. Cần huấn luyện lại model sau khi import.

Dữ liệu phải nằm trong các thư mục lớp `gtsrb/0`, `gtsrb/1`, ... Hiện lớp tùy chỉnh
`43` là `No right turn` và cần ảnh đã crop sát biển báo trong `gtsrb/43`.

```powershell
python trafficsign.py gtsrb trafficsign_model.keras --epochs 20
```

Kết quả gồm model `trafficsign_model.keras` và biểu đồ `training_history.png`.

## Dự đoán bằng CLI

Chế độ CLI vẫn được giữ lại để dùng trong kiểm thử hoặc script:

```powershell
python trafficsign.py --load-model trafficsign_model.keras --predict image.jpg --show
```

Có thể thay đổi ngưỡng chấp nhận:

```powershell
python trafficsign.py --load-model trafficsign_model.keras --predict image.jpg --confidence-threshold 0.7
```
