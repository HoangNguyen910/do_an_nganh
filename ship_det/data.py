"""Đọc bộ dữ liệu SSDD theo định dạng YOLO: images/{train,val,test} và labels/{train,val,test}."""
from pathlib import Path

from . import YOLO_DIR  # noqa: F401
from utils.dataloaders import create_dataloader

IMAGE_TYPES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def list_images(root, split):
    folder = Path(root) / 'images' / split
    if not folder.is_dir():
        raise SystemExit(f'Không thấy thư mục {folder}')
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)


def make_loader(root, split, batch, size=640, hyp=None, train=False, workers=2):
    images = list_images(root, split)
    missing = [p.name for p in images if not (Path(root) / 'labels' / split / f'{p.stem}.txt').exists()]
    if not images or missing:
        raise SystemExit(f'Kiểm tra lại tập {split}: {len(images)} ảnh, thiếu nhãn {missing[:3]}')
    return create_dataloader(str(Path(root) / 'images' / split), size, batch, 32,
                             hyp=hyp, augment=train, shuffle=train, workers=workers)[0]
