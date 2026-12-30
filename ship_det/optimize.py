"""Gộp vòng lặp trong LayerNorm và GRN để giảm số lần đọc, ghi bộ nhớ. Không đổi trọng số."""
import types

import torch
from torch.nn import functional as F

from . import YOLO_DIR  # noqa: F401
from convnextv2_dense.utils import GRN, LayerNorm


def layer_norm_fused(self, x):
    x = x.permute(0, 2, 3, 1)
    x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
    return x.permute(0, 3, 1, 2)


def grn_fused(self, x):
    # gamma * (x * Nx) + beta + x  =  beta + x * (gamma * Nx + 1)
    gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
    nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
    return torch.addcmul(self.beta, x, self.gamma * nx + 1)


def fuse_loops(model):
    """Thay hàm forward của các lớp LayerNorm (channels_first) và GRN. Trả về số lớp đã thay."""
    count = 0
    for module in model.modules():
        if isinstance(module, LayerNorm) and module.data_format == 'channels_first':
            module.forward = types.MethodType(layer_norm_fused, module)
            count += 1
        elif isinstance(module, GRN):
            module.forward = types.MethodType(grn_fused, module)
            count += 1
    return count
