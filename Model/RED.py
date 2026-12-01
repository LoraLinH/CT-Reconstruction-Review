"""Dual-domain RED-CNN based on the user's Red_CNN.py architecture.

Two independently parameterized 5-conv/5-deconv networks surround FBP.
This is a dual-domain extension, not the original image-only RED-CNN.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class RED_CNN(nn.Module):
    def __init__(self, out_ch=96, checkpoint_enabled=True):
        super().__init__()
        for index in range(1, 6):
            setattr(self, 'conv{}'.format(index), nn.Conv2d(
                1 if index == 1 else out_ch, out_ch, 5, padding=0))
            setattr(self, 'tconv{}'.format(index), nn.ConvTranspose2d(
                out_ch, 1 if index == 5 else out_ch, 5, padding=0))
        self.relu = nn.ReLU()
        self.checkpoint_enabled = checkpoint_enabled
        # Start each domain as the identity for nonnegative CT/sinogram inputs.
        nn.init.zeros_(self.tconv5.weight)
        nn.init.zeros_(self.tconv5.bias)

    def _forward_impl(self, x):
        residual_1 = x
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        residual_2 = out
        out = self.relu(self.conv3(out))
        out = self.relu(self.conv4(out))
        residual_3 = out
        out = self.relu(self.conv5(out))
        out = self.tconv1(out) + residual_3
        out = self.tconv2(self.relu(out))
        out = self.tconv3(self.relu(out)) + residual_2
        out = self.tconv4(self.relu(out))
        out = self.tconv5(self.relu(out)) + residual_1
        return self.relu(out)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or min(x.shape[-2:]) < 21:
            raise ValueError('RED-CNN expects [batch, 1, height, width], both dimensions >= 21')
        if self.training and torch.is_grad_enabled() and self.checkpoint_enabled:
            # Reentrant checkpoint API works on the server's PyTorch 1.7.
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            return checkpoint(self._forward_impl, x)
        return self._forward_impl(x)


class RED(nn.Module):
    def __init__(self, geo, opt=None):
        super().__init__()
        if geo['slices'] != 1 or geo['extent'] != 1:
            raise ValueError('Dual-domain RED expects slices=extent=1 and at least 21 views')
        self.geo = geo
        channels = getattr(opt, 'red_channels', 96)
        use_checkpoint = not getattr(opt, 'red_no_checkpoint', False)
        self.SinogramNet = RED_CNN(channels, use_checkpoint)
        self.SpatialNet = RED_CNN(channels, use_checkpoint)
        self.fbp = self._build_fbp(geo, opt)
        self.register_buffer('sino_scale', torch.tensor(getattr(opt, 'red_sino_scale', 10.)))
        self.register_buffer('image_scale', torch.tensor(getattr(opt, 'red_image_scale', .02)))
        self.register_buffer('geometry_signature', torch.tensor(
            [geo[k] for k in ('views', 'nDetecU', 'nVoxelX', 'nVoxelY',
                             'dDetecU', 'dVoxelX', 'dVoxelY', 'DSO', 'DSD',
                             'start_angle', 'end_angle')], dtype=torch.float64))

    def _build_fbp(self, geo, opt):
        from Model.model_fbp_cuda import FBP_CUDA as FBP
        fbp = FBP(geo, opt)
        # Freeze weights, but retain the derivative w.r.t. the enhanced sinogram.
        for parameter in fbp.parameters():
            parameter.requires_grad_(False)
        return fbp

    def forward(self, measured):
        if tuple(measured.shape[1:]) != (1, self.geo['views'], self.geo['nDetecU']):
            raise ValueError('RED sinogram shape differs from reconstruction geometry')
        if measured.size(0) != 1:
            raise ValueError('The shared FBP requires batch_size=1')
        padded = torch.nn.functional.pad(measured, (0, 0, 0, max(0, 21-measured.shape[-2])), mode="replicate")
        enhanced = self.SinogramNet(padded / self.sino_scale)[..., :measured.shape[-2], :] * self.sino_scale
        image = self.fbp(enhanced)
        return self.SpatialNet(image / self.image_scale) * self.image_scale

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        signature = state_dict.get(prefix + 'geometry_signature')
        if signature is not None and not torch.allclose(signature.cpu(), self.geometry_signature.cpu()):
            error_msgs.append('RED checkpoint geometry differs from --views/current geometry')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
