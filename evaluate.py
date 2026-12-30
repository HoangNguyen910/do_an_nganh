"""Đánh giá Precision, Recall, mAP50 và mAP50-95.

Bài toán chỉ có một lớp nên YOLOv5 không huấn luyện điểm phân lớp.
Vì vậy độ tin cậy chỉ lấy điểm có vật (objectness), áp dụng cho mọi mô hình.

Ví dụ: python evaluate.py --model C4 --weights weights/C4.pt --data data/SSDD
"""
import argparse
from pathlib import Path

import torch
from torch import nn

from ship_det.data import make_loader
from ship_det.model import CONFIGS, load_model
from val import run as evaluate


class ObjectnessOnly(nn.Module):
    """Đặt điểm phân lớp bằng 1 để độ tin cậy bằng đúng điểm có vật."""

    def __init__(self, model):
        super().__init__()
        self.model, self.names = model, {0: 'ship'}

    def forward(self, images, augment=False):
        predictions = self.model(images)[0].clone()
        predictions[..., 5] = 1.0
        return predictions


def main(args):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = ObjectnessOnly(load_model(args.model, args.weights)).to(device)
    loader = make_loader(args.data, args.split, args.batch, workers=args.workers)
    out = Path('runs/evaluate')
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        values = evaluate(data={'nc': 1, 'val': ''}, model=model, dataloader=loader,
                          half=False, plots=False, save_dir=out)[0][:4]
    print(f'{args.model} trên tập {args.split}:')
    for name, value in zip(('Precision', 'Recall', 'mAP50', 'mAP50-95'), values):
        print(f'  {name:<10}{100 * float(value):.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=[*CONFIGS, 'YOLOv5s'], default='C4')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', default='data/SSDD')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args())
