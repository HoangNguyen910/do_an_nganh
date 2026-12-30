"""Đo độ trễ trước và sau tối ưu, đồng thời kiểm tra đầu ra không đổi.

Batch 1, ảnh 640x640, FP32, không tính tiền xử lý và NMS.
Ví dụ: python benchmark.py --model C4 --weights weights/C4.pt --data data/SSDD
"""
import argparse
import random
import time

import cv2
import numpy as np
import torch

from ship_det.data import list_images
from ship_det.model import CONFIGS, load_model
from ship_det.optimize import fuse_loops
from utils.augmentations import letterbox

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# tên: (đổi sang NHWC, gộp tay, torch.compile)
VARIANTS = {
    'NCHW (gốc)': (False, False, False),
    'NCHW + gộp tay': (False, True, False),
    'NHWC + gộp tay': (True, True, False),
    'NCHW + gộp + compile': (False, True, True),
    'NHWC + gộp + compile': (True, True, True),
}


def layout(nhwc):
    return torch.channels_last if nhwc else torch.contiguous_format


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    image = letterbox(image, (640, 640), auto=False)[0][:, :, ::-1].transpose(2, 0, 1).copy()
    return torch.from_numpy(image).unsqueeze(0).float().div_(255)


def build(name, weights, nhwc, fuse, compiled, sample):
    model = load_model(name, weights)
    if fuse:
        if name in CONFIGS:
            fuse_loops(model)
        else:
            model = model.fuse()  # YOLOv5s: gộp BatchNorm vào tích chập
    model = model.to(DEVICE).to(memory_format=layout(nhwc))
    if compiled:
        with torch.inference_mode():
            model(sample.to(DEVICE).contiguous(memory_format=layout(nhwc)))  # tạo sẵn lưới của lớp Detect
        model = torch.compile(model)
    return model


def measure(model, images, warmup, reps):
    times = []
    for i in range(warmup + reps):
        x = images[i % len(images)]
        if DEVICE.type == 'cuda':
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model(x)
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
        else:
            begin = time.perf_counter()
            model(x)
            ms = (time.perf_counter() - begin) * 1000
        if i >= warmup:
            times.append(ms)
    return float(np.median(times))


def main(args):
    paths = list_images(args.data, 'test')
    paths = random.Random(42).sample(paths, min(args.images, len(paths)))
    images = [read_image(p) for p in paths]
    print('Thiết bị:', torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU')
    reference = None
    for title, (nhwc, fuse, compiled) in VARIANTS.items():
        if compiled and args.no_compile:
            continue
        model = build(args.model, args.weights, nhwc, fuse, compiled, images[0])
        batch = [x.to(DEVICE).contiguous(memory_format=layout(nhwc)) for x in images]
        with torch.inference_mode():
            outputs = [model(x)[0].float().cpu().clone() for x in batch]
            if reference is None:
                reference = outputs
            scale = max(r.abs().max().item() for r in reference)
            error = max((a - b).abs().max().item() for a, b in zip(outputs, reference)) / scale
            median = measure(model, batch, args.warmup, args.reps)
        print(f'{title:<24}{median:8.2f} ms   lệch đầu ra {error:.1e}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=[*CONFIGS, 'YOLOv5s'], default='C4')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', default='data/SSDD')
    parser.add_argument('--images', type=int, default=32)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--reps', type=int, default=300)
    parser.add_argument('--no-compile', action='store_true', help='bỏ các phiên bản dùng torch.compile')
    main(parser.parse_args())
