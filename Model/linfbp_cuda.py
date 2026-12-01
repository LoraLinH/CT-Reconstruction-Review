"""Lazy CUDA 11.1 extension and first-order autograd for fused LInFBP."""
import os
import re
import subprocess
from pathlib import Path
import torch
from torch.autograd.function import once_differentiable

_extension = None


def load_extension():
    global _extension
    if _extension is None:
        from torch.utils.cpp_extension import load, CUDA_HOME
        if not torch.cuda.is_available():
            raise RuntimeError('LInFBP CUDA requires CUDA-enabled PyTorch and an NVIDIA GPU')
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '.'.join(map(str, torch.cuda.get_device_capability())))
        os.environ.setdefault('MAX_JOBS', '1')
        if CUDA_HOME is None:
            raise RuntimeError('CUDA toolkit not found; set CUDA_HOME to the installed nvcc toolkit root')
        nvcc = Path(CUDA_HOME) / 'bin' / ('nvcc.exe' if os.name == 'nt' else 'nvcc')
        version_text = subprocess.check_output([str(nvcc), '--version'], universal_newlines=True)
        match = re.search(r'release\s+(\d+)\.(\d+)', version_text)
        if match and torch.version.cuda:
            toolkit_major = int(match.group(1))
            torch_major = int(torch.version.cuda.split('.')[0])
            if toolkit_major != torch_major:
                raise RuntimeError('nvcc CUDA {}.{} differs from PyTorch CUDA {}. '
                                   'Select a matching toolkit/environment before compiling.'.format(
                                       match.group(1), match.group(2), torch.version.cuda))
        print('LInFBP extension: PyTorch {} | torch CUDA {} | nvcc {} | arch {}'.format(
            torch.__version__, torch.version.cuda, str(nvcc), os.environ['TORCH_CUDA_ARCH_LIST']))
        try:
            _extension = load(
                name='linfbp_fused_cuda_v1',
                sources=[str(Path(__file__).resolve().parent / 'cuda' / 'linfbp.cu')],
                extra_cuda_cflags=['-O3', '--fmad=false'],
                extra_cflags=['-O3'], verbose=True)
        except Exception as error:
            raise RuntimeError(
                'LInFBP CUDA compilation failed. Check nvcc/CUDA_HOME, g++, ninja, '
                'and torch.version.cuda against the installed CUDA toolkit. '
                'No fallback was used.') from error
    return _extension


class _FusedBackprojection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, samples, indices, weights, pixels, views, learned):
        ctx.save_for_backward(indices, weights)
        ctx.sample_shape = samples.shape
        ctx.count = samples.numel()
        ctx.pixels, ctx.views, ctx.learned = pixels, views, learned
        return load_extension().forward(samples.contiguous(), indices, weights,
                                        pixels, views, learned)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        indices, weights = ctx.saved_tensors
        grad = load_extension().backward(
            grad_output.contiguous(), indices, weights, ctx.pixels,
            ctx.views, ctx.count, ctx.learned)
        return grad.reshape(ctx.sample_shape), None, None, None, None, None


def fused_backprojection(samples, indices, weights, pixels, views, learned):
    """Validated module supplies constant contiguous geometry on the sample GPU."""
    return _FusedBackprojection.apply(samples, indices, weights, pixels, views, learned)
