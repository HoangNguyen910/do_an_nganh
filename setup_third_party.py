"""Tải YOLOv5 v7.0, ConvNeXt V2 và trọng số ImageNet của Atto vào third_party/. Chỉ cần chạy một lần."""
import argparse
import ast
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

THIRD = Path(__file__).resolve().parent / 'third_party'
YOLO_URL = 'https://github.com/ultralytics/yolov5.git'
CONVNEXT_URL = 'https://github.com/facebookresearch/ConvNeXt-V2.git'


def clone(url, folder, *options):
    if not folder.exists():
        subprocess.run(['git', 'clone', '--depth', '1', *options, url, str(folder)], check=True)


def make_dense_package(source, target):
    """Lấy phần ConvNeXt V2 dùng tích chập thường, bỏ phần cần thư viện MinkowskiEngine."""
    target.mkdir(exist_ok=True)
    (target / '__init__.py').write_text('', encoding='utf-8')
    shutil.copy2(source / 'models/convnextv2.py', target / 'convnextv2.py')
    shutil.copy2(source / 'LICENSE', target / 'LICENSE')
    text = (source / 'models/utils.py').read_text(encoding='utf-8')
    classes = [ast.get_source_segment(text, node) for node in ast.parse(text).body
               if isinstance(node, ast.ClassDef) and node.name in {'LayerNorm', 'GRN'}]
    header = 'import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n\n'
    (target / 'utils.py').write_text(header + '\n\n\n'.join(classes) + '\n', encoding='utf-8')


def download_checkpoint(source, target):
    if target.exists():
        return
    links = re.findall(r'https://[^)\s]+', (source / 'README.md').read_text(encoding='utf-8'))
    url = next(link for link in links if link.endswith('/convnextv2_atto_1k_224_ema.pt'))
    partial = target.with_suffix('.download')
    urllib.request.urlretrieve(url, partial)
    partial.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-checkpoint', action='store_true', help='không tải trọng số ImageNet (chỉ cần khi huấn luyện)')
    args = parser.parse_args()
    THIRD.mkdir(exist_ok=True)
    clone(YOLO_URL, THIRD / 'yolov5', '--branch', 'v7.0')
    clone(CONVNEXT_URL, THIRD / 'ConvNeXt-V2')
    make_dense_package(THIRD / 'ConvNeXt-V2', THIRD / 'convnextv2_dense')
    if not args.no_checkpoint:
        download_checkpoint(THIRD / 'ConvNeXt-V2', THIRD / 'convnextv2_atto_1k_224_ema.pt')
    print('Đã chuẩn bị xong', THIRD)
