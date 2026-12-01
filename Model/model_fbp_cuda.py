"""Batch-one inference FBP: original filtering and fused linear backprojection."""
import torch
from torch import nn
from Model.model_fbp import iRadon
from Model.linfbp_cuda import load_extension


class FBP_CUDA(nn.Module):
    def __init__(self, geo, opt=None):
        super().__init__()
        if geo['slices'] != 1 or geo.get('extent', 1) != 1:
            raise ValueError('FBP_CUDA requires slices=1 and extent=1')
        self.geo = dict(geo)
        for name in ('indices', 'w1', 'w2', 'filter'):
            self.register_buffer(name, geo[name].detach().contiguous(), persistent=False)
        if self.indices.dtype != torch.float32:
            raise ValueError('Indices must be float32')
        if self.w2.dtype not in (torch.float32, torch.float64):
            raise ValueError('Weights must be float32 or float64')
        self.pixels = geo['nVoxelX'] * geo['nVoxelY']
        self.views = geo['views']
        if self.indices.numel() != self.pixels * self.views or self.w2.numel() != self.indices.numel():
            raise ValueError('Invalid geometry sizes')
        if not torch.isfinite(self.indices).all().item() or self.indices.min().item() < 0 or self.indices.max().item() > geo['views'] * geo['nDetecU'] - 1:
            raise ValueError('Indices must be finite and nonnegative')
        self.extension = load_extension()

    def forward(self, inputs):
        if tuple(inputs.shape) != (1, 1, self.views, self.geo['nDetecU']):
            raise ValueError('FBP_CUDA requires [1, 1, views, detectors]')
        if not inputs.is_cuda or inputs.device != self.indices.device or inputs.dtype != torch.float32:
            raise ValueError('Input must be CUDA float32 on the geometry device')
        geo = dict(self.geo, filter=self.filter)
        filtered = iRadon((inputs * self.w1).float(), geo).float().contiguous()
        from Model.linfbp_cuda import fused_backprojection
        output = fused_backprojection(
            filtered, self.indices.reshape(-1), self.w2.reshape(-1), self.pixels, self.views, False)
        return output.reshape(1, 1, self.geo['nVoxelX'], self.geo['nVoxelY'])
