"""Thêm YOLOv5 và ConvNeXt V2 trong third_party vào đường dẫn import."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YOLO_DIR = ROOT / 'third_party' / 'yolov5'
ATTO_CHECKPOINT = ROOT / 'third_party' / 'convnextv2_atto_1k_224_ema.pt'

if not YOLO_DIR.exists():
    raise SystemExit('Chưa có mã nguồn YOLOv5 và ConvNeXt V2. Hãy chạy trước: python setup_third_party.py')
for path in (ROOT / 'third_party', YOLO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if not hasattr(np, 'trapz'):  # NumPy mới đã bỏ tên này, YOLOv5 v7.0 vẫn dùng
    np.trapz = np.trapezoid
