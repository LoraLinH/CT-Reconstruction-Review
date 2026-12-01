"""Sinogram-only statistical restoration followed by ordinary FBP; no training."""
import json
import os
import numpy as np
import torch
from torch import nn
from Solver.ssr import restore_ssr
from Solver.ssrFBP import SSRFBP


class SSR(nn.Module):
    def __init__(self, geo, opt):
        super().__init__()
        if geo['slices'] != 1 or geo['extent'] != 1:
            raise ValueError('SSR expects a single 2D slice')
        self.geo, self.opt, self.settings = geo, opt, opt.ssr_settings
        if self.settings['input'] != 'log-surrogate':
            raise ValueError('SSR model uses existing projections without simulated acquisition noise')
        self.projector = SSRFBP(geo, self.settings['gpu_index'])
        self.sample_index = 0
        os.makedirs(opt.target_folder, exist_ok=True)
        self.trace_path = os.path.join(opt.target_folder, 'ssr_samples.jsonl')
        with open(self.trace_path, 'w', encoding='utf-8'):
            pass
        self.last_noisy_fbp = None
        self.last_input_fbp = None

    def forward(self, measured):
        if tuple(measured.shape[1:]) != (1,) + self.projector.shape:
            raise ValueError('SSR input sinogram differs from the acquisition geometry')
        settings = self.settings
        outputs, baselines = [], []
        for sample in measured.detach().cpu().numpy():
            source = sample[0].astype(np.float64)
            initial = np.maximum(source, 0.)
            counts = settings['i0']*np.exp(-initial)
            acquisition = dict(acquisition='direct projection of low-dose image' if self.opt.low_dose
                               else 'direct projection of normal-dose image',
                               statistical_input='deterministic pseudo-counts inferred from the input projection',
                               real_photon_measurements=False, additional_noise=False, seed_active=False,
                               negative_input_line_integrals_clamped=int((source < 0).sum()))
            restored, report = restore_ssr(counts, settings['i0'], beta=settings['beta'],
                iterations=settings['iterations'], tolerance=settings['tolerance'],
                blur_kernel=settings['blur_kernel'], scatter=settings['scatter'],
                electronic_std=settings['electronic_std'], device=settings['device'],
                gpu_index=settings['gpu_index'], initial_line_integrals=initial)
            restored_mono, naive_mono = restored, source
            image = self.projector.reconstruct(restored_mono)
            noisy_fbp = self.projector.reconstruct(naive_mono)
            report.update(acquisition, sample_index=self.sample_index, geometry=self.geo['mode'],
                          source_image='low-dose reprojected image' if self.opt.low_dose else 'normal-dose image',
                          beam_hardening='identity',
                          beam_hardening_lut=self.settings['bh_lut'],
                          baseline='ordinary Ram-Lak FBP from the original input projection',
                          baseline_log_count_floor=None, filter_fit_uses_reference=False)
            with open(self.trace_path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(report, allow_nan=False)+'\n')
            if self.sample_index == 0:
                np.savez_compressed(os.path.join(self.opt.target_folder, 'ssr_first_sample.npz'),
                    counts=counts, source_line_integrals=sample[0], naive_line_integrals=naive_mono,
                    restored_line_integrals=restored_mono, reconstruction=image,
                    input_fbp=noisy_fbp, noisy_fbp=noisy_fbp)
                print('SSR: {} | {} | objective {:.6g} -> {:.6g} (decrease={:.6g}) | {} iterations'.format(
                    report['acquisition'], report['device'], report['objective_initial'],
                    report['objective_final'], report['objective_initial']-report['objective_final'],
                    report['iterations']))
            outputs.append(image[None])
            baselines.append(noisy_fbp[None])
            self.sample_index += 1
        self.last_input_fbp = np.stack(baselines)
        self.last_noisy_fbp = self.last_input_fbp  # compatibility alias; no extra noise is added
        return torch.from_numpy(np.stack(outputs)).to(device=measured.device, dtype=measured.dtype)
