"""Mô hình ConvNeXt V2-Atto + ASFF + head YOLOv5."""
from collections import OrderedDict

import torch
import yaml
from torch import nn
from torch.nn import functional as F

from . import YOLO_DIR
from convnextv2_dense.convnextv2 import convnextv2_atto
from models.yolo import Detect, Model

CHANNELS = dict(P2=40, P3=80, P4=160, P5=320)
CONFIGS = dict(C1=('P2', 'P3', 'P4'), C2=('P2', 'P3', 'P5'),
               C3=('P2', 'P4', 'P5'), C4=('P3', 'P4', 'P5'))
STRIDES = (8, 16, 32)
ANCHORS = yaml.safe_load((YOLO_DIR / 'models/yolov5s.yaml').read_text(encoding='utf-8'))['anchors']


class AttoBackbone(nn.Module):
    """Trả về bốn mức đặc trưng P2, P3, P4, P5."""

    def __init__(self, checkpoint=None):
        super().__init__()
        base = convnextv2_atto(num_classes=1000)
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
            base.load_state_dict(state, strict=True)
        self.downsample_layers, self.stages = base.downsample_layers, base.stages
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, images):
        x = (images - self.mean) / self.std
        features = OrderedDict()
        for name, down, stage in zip(CHANNELS, self.downsample_layers, self.stages):
            x = stage(down(x))
            features[name] = x
        return features


class ASFFBranch(nn.Module):
    """Đưa ba mức về cùng kích thước rồi cộng theo trọng số học được tại từng vị trí."""

    def __init__(self, channels, width):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(c, width, 1, bias=False) for c in channels)
        self.compress = nn.ModuleList(nn.Conv2d(width, 8, 1) for _ in channels)
        self.logits = nn.Conv2d(24, 3, 1)
        self.refine = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.SiLU())

    def forward(self, sources, target):
        aligned = []
        for x, projection in zip(sources, self.projections):
            if x.shape[-2] > target[0]:
                x = F.adaptive_avg_pool2d(x, target)
            x = projection(x)
            if x.shape[-2:] != target:
                x = F.interpolate(x, size=target, mode='nearest')
            aligned.append(x)
        compressed = torch.cat([layer(x) for layer, x in zip(self.compress, aligned)], dim=1)
        weights = self.logits(compressed).softmax(dim=1)
        fused = sum(x * weights[:, i:i + 1] for i, x in enumerate(aligned))
        return self.refine(fused), weights


class ShipDetector(nn.Module):
    def __init__(self, config, checkpoint=None, hyp=None, width=128):
        super().__init__()
        self.levels = CONFIGS[config]
        self.hyp = dict(hyp or {})
        self.names = {0: 'ship'}
        backbone = AttoBackbone(checkpoint)
        neck = nn.ModuleList(ASFFBranch([CHANNELS[p] for p in self.levels], width) for _ in STRIDES)
        head = Detect(nc=1, anchors=ANCHORS, ch=[width] * 3)
        head.stride = torch.tensor(STRIDES, dtype=torch.float32)
        head.anchors.div_(head.stride.view(-1, 1, 1))
        self.model = nn.ModuleList([backbone, neck, head])  # hàm loss của YOLOv5 đọc model[-1]

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        head = self.model[-1]
        head.stride = fn(head.stride)
        head.grid = [fn(t) for t in head.grid]
        head.anchor_grid = [fn(t) for t in head.anchor_grid]
        return self

    def forward(self, images):
        height, width = images.shape[-2:]
        features = self.model[0](images)
        sources = [features[p] for p in self.levels]
        fused = [branch(sources, (height // s, width // s))[0] for branch, s in zip(self.model[1], STRIDES)]
        return self.model[2](fused)


def load_model(name, weights):
    """Nạp C1-C4 hoặc YOLOv5s từ file best.pt."""
    if name in CONFIGS:
        model = ShipDetector(name)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['model'], strict=True)
    else:
        checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
        model = checkpoint.get('ema') or checkpoint['model']
        if isinstance(model, dict):
            state = model
            model = Model(str(YOLO_DIR / 'models/yolov5s.yaml'), ch=3, nc=1)
            model.load_state_dict(state, strict=True)
        model.names = {0: 'ship'}
    return model.float().eval()
