"""LEARN adapted to this project's acquisition geometry and training loop.

Reference architecture: jhernandezga/CT_Reconstruction_LEARN_paper/model.py.
The referenced implementation updates with FBP(Ax-y), rather than A.T(Ax-y).
The forward projector's autograd bridge uses ASTRA backprojection.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from Model.model_fbp_cuda import FBP_CUDA as FBP
from Solver.astraProjection import AstraProjection, project_tensor


class LEARNBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.regularizer = nn.Sequential(
            nn.Conv2d(1, 48, 5, padding=2), nn.ReLU(),
            nn.Conv2d(48, 48, 5, padding=2), nn.ReLU(),
            nn.Conv2d(48, 1, 5, padding=2))
        for layer in self.regularizer:
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                nn.init.zeros_(layer.bias)

    def forward(self, image, measured, projector, fbp):
        residual = project_tensor(image, projector) - measured
        data_update = fbp(residual)
        return image - self.alpha * data_update - self.regularizer(image)


class LEARN(nn.Module):
    def __init__(self, geo, opt=None):
        super().__init__()
        if geo['slices'] != 1 or geo['extent'] != 1:
            raise ValueError('LEARN expects single-slice reconstruction and extent=1')
        self.geo = geo
        self.projector_backend = getattr(opt, 'learn_projector', 'cuda')
        self.projector = AstraProjection(geo, backend=self.projector_backend)
        self.fbp = self._build_fbp(geo, opt)
        self.blocks = nn.ModuleList([LEARNBlock() for _ in range(getattr(opt, 'learn_stages', 30))])
        self.checkpoint_blocks = not getattr(opt, 'learn_no_checkpoint', False)
        self.register_buffer('projector_signature', torch.tensor(
            int(self.projector_backend == 'cuda'), dtype=torch.int64))
        self.register_buffer('geometry_signature', torch.tensor(
            [geo[key] for key in ['nVoxelX', 'nVoxelY', 'nDetecU', 'views', 'sVoxelX',
                                 'sVoxelY', 'dDetecU', 'DSO', 'DOD', 'start_angle', 'end_angle']],
            dtype=torch.float64))

    def _build_fbp(self, geo, opt):
        fbp = FBP(geo, opt)
        for parameter in fbp.parameters():
            parameter.requires_grad_(False)
        return fbp

    def forward(self, measured):
        if measured.shape[1:] != (1, self.geo['views'], self.geo['nDetecU']):
            raise ValueError('Sinogram shape does not match LEARN geometry')
        if measured.size(0) != 1:
            raise ValueError('The shared FBP initializer currently requires batch_size=1')
        image = self.fbp(measured)
        if self.training and torch.is_grad_enabled() and self.checkpoint_blocks:
            # Required by the reentrant checkpoint API in the server's older PyTorch.
            # Preserve the initializer's graph when FBP is learnable.
            if not image.requires_grad:
                image = image.detach().requires_grad_()
            for block in self.blocks:
                image = checkpoint(block, image, measured, self.projector, self.fbp)
        else:
            for block in self.blocks:
                image = block(image, measured, self.projector, self.fbp)
        return image

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        backend_key = prefix + 'projector_signature'
        # Checkpoints from the previous implementation always used CPU.
        saved_backend = state_dict.get(backend_key, torch.tensor(0, dtype=torch.int64))
        if saved_backend.item() != self.projector_signature.item():
            error_msgs.append('LEARN checkpoint projector differs from --learn-projector; '
                              'CPU and CUDA projectors use different discretizations')
        elif backend_key not in state_dict:
            state_dict[backend_key] = saved_backend
        saved_geometry = state_dict.get(prefix + 'geometry_signature')
        if saved_geometry is not None and not torch.allclose(
                saved_geometry.cpu(), self.geometry_signature.cpu()):
            error_msgs.append('LEARN checkpoint acquisition geometry differs from --views/current geometry')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
