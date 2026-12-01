
import json
import os
import numpy as np
import torch
from torch import nn
from Solver.asdPOCS import AstraART, AstraSARTCUDA, solve_asd_pocs


class ASDPOCS(nn.Module):
    def __init__(self, geo, opt):
        super().__init__()
        if geo['slices'] != 1 or geo['extent'] != 1 or geo['mode'] not in ('fanflat', 'parallel'):
            raise ValueError('ASD-POCS expects 2D fanflat geometry, slices=extent=1')
        self.geo = geo
        self.backend = opt.asd_backend
        if self.backend == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('GPU ASD-POCS requires CUDA-enabled PyTorch; use --asd-backend cpu for ART')
            if opt.asd_gpu_index >= torch.cuda.device_count():
                raise ValueError('--asd-gpu-index exceeds visible CUDA devices')
            self.device = torch.device('cuda', opt.asd_gpu_index)
            self.projector = AstraSARTCUDA(geo, opt.asd_gpu_index)
        else:
            self.device = torch.device('cpu')
            self.projector = AstraART(geo)
        self.settings = opt.asd_settings
        self.sample_index = 0
        self.status_counts = {}
        os.makedirs(opt.target_folder, exist_ok=True)
        self.trace_path = os.path.join(opt.target_folder, 'asd_iterations.jsonl')
        with open(self.trace_path, 'w', encoding='utf-8'):
            pass

    def forward(self, measured):
        if tuple(measured.shape[1:]) != (1, self.geo['views'], self.geo['nDetecU']):
            raise ValueError('ASD-POCS input shape does not match acquisition geometry')
        outputs = []
        samples = measured.detach().to(self.device) if self.backend == 'cuda' else measured.detach().cpu().numpy()
        for sample in samples:
            image, report = solve_asd_pocs(sample[0], self.projector,
                (self.geo['nVoxelY'], self.geo['nVoxelX']), **self.settings)
            report['sample_index'] = self.sample_index
            self.sample_index += 1
            status = report['stop_reason']
            self.status_counts[status] = self.status_counts.get(status, 0) + 1
            if not report['constraint_satisfied']:
                self.status_counts['constraint_unsatisfied'] = self.status_counts.get('constraint_unsatisfied', 0) + 1
            with open(self.trace_path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(report, allow_nan=False) + '\n')
            outputs.append(image[None])
        output = torch.stack(outputs) if self.backend == 'cuda' else torch.from_numpy(np.stack(outputs))
        return output.to(device=measured.device, dtype=measured.dtype)
