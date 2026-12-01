"""Evaluation adapter: fit one MR-FBP filter per input, without reference images."""
import json
import os
import numpy as np
import torch
from torch import nn
from Solver.mrFBPProjection import MRFBPProjection
from Solver.mrFBP import solve_mr_fbp


class MRFBP(nn.Module):
    def __init__(self, geo, opt):
        super().__init__()
        if geo['slices'] != 1 or geo['extent'] != 1:
            raise ValueError('MR-FBP expects a single 2D slice')
        self.geo, self.opt = geo, opt
        self.projector = MRFBPProjection(geo, backend=opt.mrfbp_backend, gpu_index=opt.mrfbp_gpu_index,
                                        fan_model=opt.mrfbp_fan_model)
        self.sample_index = 0
        self.directory = os.path.join(opt.target_folder, 'filters')
        os.makedirs(self.directory, exist_ok=True)
        self.trace_path = os.path.join(opt.target_folder, 'mrfbp_samples.jsonl')
        with open(self.trace_path, 'w', encoding='utf-8'):
            pass

    def forward(self, measured):
        if tuple(measured.shape[1:]) != (1, self.geo['views'], self.geo['nDetecU']):
            raise ValueError('MR-FBP sinogram shape differs from acquisition geometry')
        outputs = []
        for sample in measured.detach().cpu().numpy():
            image, report, fitted_filter = solve_mr_fbp(
                sample[0] / self.projector.length_unit, self.projector,
                self.opt.mrfbp_linear_bins, self.opt.mrfbp_rcond,
                source_options=dict(reg_grad=self.opt.mrfbp_reg_grad),
                output_support=self.opt.mrfbp_output_support)
            report.update(sample_index=self.sample_index, geometry=self.geo['mode'],
                          reconstruction_family=self.projector.reconstruction_family,
                          physical_length_per_reference_pixel=self.projector.length_unit,
                          input_to_reference_scale=1. / self.projector.length_unit)
            np.savez_compressed(os.path.join(self.directory, '{:05d}.npz'.format(self.sample_index)), **fitted_filter)
            with open(self.trace_path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(report, allow_nan=False) + '\n')
            self.sample_index += 1
            outputs.append(image[None])
        return torch.from_numpy(np.stack(outputs)).to(device=measured.device, dtype=measured.dtype)
