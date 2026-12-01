
import numpy as np
import torch 
import torch.nn as nn
from Model.utils import DotProduct
from torch.nn import functional as F

from Model.utils import ResidualBlock


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv1d(in_features, hidden_features, kernel_size=3, padding=1)
        self.act = act_layer()
        self.fc2 = nn.Conv1d(hidden_features, out_features, kernel_size=3, padding=1)
        self.drop = nn.Dropout(drop)
        # nn.init.xavier_normal_(self.fc1.weight.data)
        # nn.init.constant_(self.fc1.bias, 0.01)
        # # nn.init.xavier_normal_(self.fc2.weight.data)
        # nn.init.constant_(self.fc2.weight, 0.01)
        # nn.init.constant_(self.fc2.bias, 0.01)
        # self.fc2.weight.data[0, ...] = 0.1

    def forward(self, input):

        x = self.fc1(input)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        # return x
        return x

# class SinoNet(nn.Module):
#     def __init__(self, bp_channel, num_filters):
#         super(SinoNet, self).__init__()
#         model_list = [nn.Conv2d(bp_channel, num_filters, kernel_size=3, stride=1, padding=1, bias=True),
#                       nn.GroupNorm(num_channels=num_filters, num_groups=1, affine=False), nn.LeakyReLU(0.2, True)]
#         model_list += [nn.Conv2d(num_filters, num_filters*4, kernel_size=3, stride=1, padding=1, bias=True),
#                       nn.GroupNorm(num_channels=num_filters*4, num_groups=1, affine=False), nn.LeakyReLU(0.2, True)]
#         # model_list += [ResidualBlock(planes=num_filters * 4), ResidualBlock(planes=num_filters * 4),
#         #                ResidualBlock(planes=num_filters * 4)]
#         # model_list += [ResidualBlock(planes=num_filters * 4), ResidualBlock(planes=num_filters * 4),
#         #                ResidualBlock(planes=num_filters * 4)]
#         # model_list += [ResidualBlock(planes=num_filters * 4), ResidualBlock(planes=num_filters * 4),
#         #                ResidualBlock(planes=num_filters * 4)]
#         # model_list += [ResidualBlock(planes=num_filters * 4), ResidualBlock(planes=num_filters * 4),
#         #                ResidualBlock(planes=num_filters * 4)]
#
#         model_list += [nn.Conv2d(num_filters * 4, num_filters, kernel_size=3, stride=1, padding=1, bias=True)]
#         self.model = nn.Sequential(*model_list)
#
#     def forward(self, input):
#         return self.model(input)

# class ConvMlp(nn.Module):
#     def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU, drop=0.):
#         super().__init__()
#         out_features = out_features or in_features
#         hidden_features = hidden_features or in_features
#         self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=3, padding=1)
#         self.act = act_layer()
#         self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=3, padding=1)
#         self.drop = nn.Dropout(drop)
#
#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.act(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x

class LearnedBackProjNet(nn.Module):
    def __init__(self, geo, channel=8, learn=False):
        super(LearnedBackProjNet, self).__init__()
        self.geo = geo
        self.learn = learn
        self.channel = channel
        self.range_x_num = 5
        range_x = np.linspace(-1,1,self.range_x_num*2+1)*np.pi
        kernel = [np.ones_like(range_x), np.cos(range_x), np.sin(range_x),
                  np.cos(2*range_x), np.sin(2*range_x), np.cos(3*range_x), np.sin(3*range_x)]
        self.kernel = torch.tensor(np.asarray(kernel), dtype=torch.float)
        # self.project = SinoNet(channel, len(kernel))
        # self.project = Mlp(channel, len(kernel)*channel*2, (self.range_x_num*2+1) * channel)
        self.project = Mlp(channel, (self.range_x_num*2+1) * channel * 2, (self.range_x_num*2+1) * channel)
        self.register_parameter('weight', None)
        self.register_parameter('bias', None)
        self.initialize_linear_interpolation()

    def initialize_linear_interpolation(self):
        """GELU(x)-GELU(-x)=x: initialize each learned sample as signed input."""
        with torch.no_grad():
            self.project.fc1.bias.zero_()
            self.project.fc2.weight.zero_()
            self.project.fc2.bias.zero_()
            for channel in range(self.channel):
                positive, negative = 2 * channel, 2 * channel + 1
                self.project.fc1.weight[positive].zero_()
                self.project.fc1.weight[negative].zero_()
                self.project.fc1.weight[positive, channel, 1] = 1.
                self.project.fc1.weight[negative, channel, 1] = -1.
                for sample in range(2 * self.range_x_num + 1):
                    output = channel * (2 * self.range_x_num + 1) + sample
                    self.project.fc2.weight[output, positive, 1] = 1.
                    self.project.fc2.weight[output, negative, 1] = -1.

"""Legacy module name: ordinary FBP warmup, then direct learned interpolation."""
import torch
import torch.nn as nn


from Solver.interpolationSchedule import interpolation_scale


class ScheduledBackProjNet(LearnedBackProjNet):
    def __init__(self, geo, channel=1, warmup_epochs=2, ramp_epochs=5):
        super().__init__(geo, channel)
        self.register_buffer('interpolation_version', torch.tensor(2, dtype=torch.long))
        self.register_buffer('learned_enabled', torch.tensor(False))
        self.register_buffer('warmup_epochs', torch.tensor(warmup_epochs, dtype=torch.long))
        self.register_buffer('completed_epochs', torch.tensor(0, dtype=torch.long))
        self.set_training_epoch(0)

    def set_training_epoch(self, epoch):
        scale = interpolation_scale(epoch, int(self.warmup_epochs.item()))
        self.learned_enabled.fill_(bool(scale))
        self.use_learned = bool(scale)  # Avoid CUDA .item() in each forward.
        for parameter in self.project.parameters():
            parameter.requires_grad_(scale > 0)
        return scale

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        version = state_dict.get(prefix + 'interpolation_version')
        if version is None or int(version.item()) != 2:
            error_msgs.append('Old residual/weighted LInFBP checkpoint cannot be used as a full '
                              'interpolator. Start a new run in a new directory.')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
        self.use_learned = bool(self.learned_enabled.item())
        for parameter in self.project.parameters():
            parameter.requires_grad_(self.use_learned)



"""CUDA replacement for ordinary-FBP warmup/direct learned interpolation."""
import torch

from Model.linfbp_cuda import fused_backprojection, load_extension


class BackProjNet(ScheduledBackProjNet):
    def __init__(self, geo, channel=1, warmup_epochs=2, ramp_epochs=5):
        if channel != 1 or geo.get('extent', 1) != 1:
            raise ValueError('Fused LInFBP CUDA supports channel=1 and extent=1')
        super().__init__(geo, channel, warmup_epochs, ramp_epochs)
        pixels, views = geo['nVoxelX'] * geo['nVoxelY'], geo['views']
        indices = geo['indices'].detach().reshape(-1).contiguous()
        weights = geo['w2'].detach().reshape(-1).contiguous()
        if geo['indices'].requires_grad or geo['w2'].requires_grad:
            raise ValueError('Fused CUDA expects constant geometry')
        if indices.dtype != torch.float32:
            raise ValueError('Fused CUDA requires float32 indices; regenerate the index cache')
        if weights.dtype not in (torch.float32, torch.float64):
            raise ValueError('Geometry weights must be float32 or float64')
        if indices.numel() != pixels * views or weights.numel() != pixels * views:
            raise ValueError('Fused CUDA geometry sizes do not match image/views')
        if not torch.isfinite(indices).all().item() or not torch.isfinite(weights).all().item():
            raise ValueError('Fused CUDA geometry must be finite')
        if indices.min().item() < 0 or indices.max().item() > views * geo['nDetecU'] - 1:
            raise ValueError('Fused CUDA indices are outside the sinogram')
        self.register_buffer('_cuda_indices', indices, persistent=False)
        self.register_buffer('_cuda_weights', weights, persistent=False)

    def forward_image(self, inputs, weights):
        views, detector = self.geo['views'], self.geo['nDetecU']
        if tuple(inputs.shape) != (1, 1, views, detector):
            raise ValueError('Fused LInFBP CUDA expects shape [1, 1, views, detector]')
        if not inputs.is_cuda or inputs.dtype != torch.float32:
            raise ValueError('Fused LInFBP CUDA expects CUDA float32 inputs')
        if inputs.device != self._cuda_indices.device or inputs.device != self._cuda_weights.device:
            raise ValueError('Move the complete FBP module and geometry to the input GPU')
        if self.use_learned:
            x = inputs.permute(0, 2, 1, 3).reshape(views, 1, detector)
            x = self.project(x)
            # Match original [view, detector, 11 learned samples] layout.
            samples = x.reshape(1, views, 1, 11, detector)
            samples = samples.permute(0, 2, 1, 4, 3).contiguous().reshape(-1)
        else:
            samples = inputs.reshape(-1)
        pixels = self.geo['nVoxelX'] * self.geo['nVoxelY']
        output = fused_backprojection(samples, self._cuda_indices,
                                     self._cuda_weights, pixels, views, self.use_learned)
        return output.reshape(1, 1, self.geo['nVoxelX'], self.geo['nVoxelY'])

    def prepare_cuda(self):
        load_extension()


