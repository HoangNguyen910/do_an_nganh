# Phát hiện tàu trong ảnh SAR bằng ConvNeXt V2-Atto, ASFF và YOLOv5

Đồ án ngành Kỹ thuật máy tính. Sinh viên: Nguyễn Việt Hoàng, 23020815. Giảng viên hướng dẫn: TS. Nguyễn Kiêm Hùng.

Mô hình gồm backbone ConvNeXt V2-Atto, neck ASFF ba đầu vào và head YOLOv5. Bốn cấu hình C1–C4 khác nhau ở ba mức đặc trưng đưa vào ASFF.

## Kết quả trên tập test SSDD

| Mô hình | Mức đặc trưng | mAP50 | mAP50-95 | Tham số (triệu) | GFLOPs |
|---|---|---|---|---|---|
| YOLOv5s | – | 98,39 | 69,95 | 7,02 | 15,9 |
| C1 | P2, P3, P4 | 97,15 | 65,80 | 3,95 | 11,9 |
| C2 | P2, P3, P5 | 96,95 | 65,86 | 4,02 | 11,9 |
| C3 | P2, P4, P5 | 97,52 | 67,49 | 4,05 | 11,8 |
| **C4** | P3, P4, P5 | 97,15 | 67,85 | 4,06 | 11,9 |

C4 được chọn theo tập validation. Gộp vòng lặp giảm độ trễ của C4 từ 13,76 ms xuống 8,75 ms trên Tesla T4 (FP32, batch 1).

Các số trên chạy bằng notebook trên Kaggle, nằm trong `notebooks/`. Các file `.py` là phần code đó được tách ra để đọc và chạy trên máy cá nhân.

## Cấu trúc

```
ship_det/model.py       mô hình: backbone, ASFF, head
ship_det/optimize.py    gộp vòng lặp cho LayerNorm và GRN
ship_det/data.py        đọc dữ liệu
train.py                huấn luyện
evaluate.py             tính Precision, Recall, mAP
benchmark.py            đo độ trễ trước và sau tối ưu
demo/app.py             ứng dụng demo
notebooks/              notebook đã chạy trên Kaggle
data/SSDD/              dữ liệu (không đưa lên GitHub)
weights/                trọng số C4.pt, YOLOv5s.pt (không đưa lên GitHub)
```

Dữ liệu theo định dạng YOLO:

```
data/SSDD/images/{train,val,test}
data/SSDD/labels/{train,val,test}
```

## Cách chạy

Cần Python 3.10–3.13 và Git.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python setup_third_party.py

python evaluate.py --model C4 --weights weights/C4.pt
python benchmark.py --model C4 --weights weights/C4.pt
python train.py --config C4
```

Huấn luyện nên chạy trên máy có GPU. Trên Windows, nếu `benchmark.py` báo lỗi ở `torch.compile` thì thêm `--no-compile`.

Ứng dụng demo cần thư mục `demo/mo_hinh` và `demo/anh_test`, tạo bằng `notebooks/dong-goi-demo.ipynb`:

```
pip install -r demo/requirements.txt
python demo/app.py
```

## Mã nguồn tham khảo

- YOLOv5 v7.0: https://github.com/ultralytics/yolov5
- ConvNeXt V2: https://github.com/facebookresearch/ConvNeXt-V2
