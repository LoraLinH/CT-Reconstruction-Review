"""Projection completion adapter; the downstream FBP uses its own dense geometry."""
import torch
from torch import nn
from Utils.sinogramInterpolation import angular_interpolation_matrix, periodic_hermite


class SinogramInterpolationFBP(nn.Module):
    def __init__(self, reconstruction, input_views=90, output_views=360, method='cubic', alpha=0.5):
        super().__init__()
        self.reconstruction = reconstruction
        self.input_views = input_views
        self.output_views = output_views
        self.method = method
        self.alpha = alpha
        if method in ('cubic', 'linear'):
            self.register_buffer('angular_weights', torch.from_numpy(
                angular_interpolation_matrix(input_views, output_views, method)))
        elif method not in ('pchip', 'cubic-hermite'):
            raise ValueError('Unknown interpolation method: ' + method)

    def forward(self, sinogram):
        # Existing dataset layout: [batch, channel, angle, detector].
        if sinogram.ndim != 4 or sinogram.shape[-2] != self.input_views:
            raise ValueError('Expected [batch, channel, {}, detector] sinogram'.format(self.input_views))
        if self.method in ('pchip', 'cubic-hermite'):
            dense = periodic_hermite(sinogram, self.output_views, self.method, self.alpha,
                                     concatenate=torch.cat, where=torch.where,
                                     asarray=lambda x: torch.as_tensor(
                                         x, dtype=sinogram.dtype, device=sinogram.device))
        else:
            dense = torch.matmul(self.angular_weights.to(dtype=sinogram.dtype), sinogram)
        return self.reconstruction(dense)
