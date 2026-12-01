"""ASTRA fanflat projection and backprojection, with a PyTorch autograd bridge.

CUDA uses FP_CUDA/BP_CUDA; CPU uses line_fanflat/BP. The data2d interface
retains host transfers for compatibility with older ASTRA/PyTorch installs.
"""
import numpy as np

from Utils.ctGeometry import astra_geometries


class AstraProjection:
    def __init__(self, geo, backend='cpu', gpu_index=0):
        import astra
        if backend not in ('cpu', 'cuda'):
            raise ValueError('ASTRA backend must be cpu or cuda')
        if gpu_index < 0:
            raise ValueError('ASTRA GPU index must be nonnegative')
        if backend == 'cuda' and hasattr(astra, 'use_cuda') and not astra.use_cuda():
            raise RuntimeError('LEARN requires a CUDA-enabled ASTRA installation; '
                               'use --learn-projector cpu to explicitly select CPU')
        if geo['mode'] not in ('fanflat', 'parallel'):
            raise ValueError('LEARN currently expects the shared fanflat experimental geometry')
        self.astra = astra
        self.geo = geo
        self.backend = backend
        self.gpu_index = gpu_index
        self.projector_id = None
        self._cuda_data = []
        self._cuda_algorithms = []
        self._cuda_ready = False
        self.volume, self.projection = astra_geometries(geo, astra)

    def set_gpu_index(self, index):
        if index < 0:
            raise ValueError('ASTRA GPU index must be nonnegative')
        if self.backend == 'cuda' and index != self.gpu_index:
            self.close()
            self.gpu_index = index

    def _prepare_cuda(self):
        if self._cuda_ready:
            return
        try:
            self._image_id = self.astra.data2d.create('-vol', self.volume)
            self._cuda_data.append(self._image_id)
            self._sino_id = self.astra.data2d.create('-sino', self.projection)
            self._cuda_data.append(self._sino_id)
            for name, image_key in [('FP_CUDA', 'VolumeDataId'),
                                    ('BP_CUDA', 'ReconstructionDataId')]:
                config = self.astra.astra_dict(name)
                config.update(ProjectionDataId=self._sino_id,
                              option={'GPUindex': self.gpu_index})
                config[image_key] = self._image_id
                self._cuda_algorithms.append(self.astra.algorithm.create(config))
            self._cuda_ready = True
        except Exception as error:
            self.close()
            raise RuntimeError('Could not initialize ASTRA FP_CUDA/BP_CUDA on GPU {}. '
                               'Check the ASTRA CUDA build and GPU availability.'.format(self.gpu_index)) from error

    def _apply_cuda(self, values, adjoint=False):
        self._prepare_cuda()
        try:
            if adjoint:
                self.astra.data2d.store(self._sino_id, np.ascontiguousarray(values, dtype=np.float32))
                self.astra.algorithm.run(self._cuda_algorithms[1])
                output_id = self._image_id
            else:
                self.astra.data2d.store(self._image_id, np.ascontiguousarray(values, dtype=np.float32))
                # FP_CUDA accumulates into its output: clear before every call,
                # including activation-checkpoint recomputation.
                self.astra.data2d.store(self._sino_id, 0)
                self.astra.algorithm.run(self._cuda_algorithms[0])
                output_id = self._sino_id
            return np.array(self.astra.data2d.get(output_id), dtype=np.float32, copy=True)
        except Exception:
            self.close()
            raise

    def _projector(self):
        if self.projector_id is None:
            self.projector_id = self.astra.create_projector('line' if self.geo['mode'] == 'parallel' else 'line_fanflat', self.projection, self.volume)
        return self.projector_id

    def forward_numpy(self, image):
        if self.backend == 'cuda':
            return self._apply_cuda(image)
        image = np.ascontiguousarray(image, dtype=np.float32)
        identifier, result = self.astra.create_sino(image, self._projector())
        try:
            return np.array(result, dtype=np.float32, copy=True)
        finally:
            self.astra.data2d.delete(identifier)

    def adjoint_numpy(self, sinogram):
        if self.backend == 'cuda':
            return self._apply_cuda(sinogram, adjoint=True)
        # This is unfiltered BP, the derivative of the forward projector.
        # LEARN's forward update itself uses the project's filtered BP below.
        identifiers = []
        algorithm = None
        try:
            sino_id = self.astra.data2d.create('-sino', self.projection,
                                             np.ascontiguousarray(sinogram, dtype=np.float32))
            identifiers.append(sino_id)
            image_id = self.astra.data2d.create('-vol', self.volume)
            identifiers.append(image_id)
            config = self.astra.astra_dict('BP')
            config.update(ProjectorId=self._projector(), ProjectionDataId=sino_id,
                          ReconstructionDataId=image_id)
            algorithm = self.astra.algorithm.create(config)
            self.astra.algorithm.run(algorithm)
            return np.array(self.astra.data2d.get(image_id), dtype=np.float32, copy=True)
        finally:
            if algorithm is not None:
                self.astra.algorithm.delete(algorithm)
            for identifier in identifiers:
                self.astra.data2d.delete(identifier)

    def apply_numpy(self, batch, adjoint=False):
        operation = self.adjoint_numpy if adjoint else self.forward_numpy
        return np.stack([np.stack([operation(image) for image in sample]) for sample in batch])

    def close(self):
        for identifier in self._cuda_algorithms:
            self.astra.algorithm.delete(identifier)
        self._cuda_algorithms.clear()
        for identifier in self._cuda_data:
            self.astra.data2d.delete(identifier)
        self._cuda_data.clear()
        self._cuda_ready = False
        if self.projector_id is not None:
            self.astra.projector.delete(self.projector_id)
            self.projector_id = None


def project_tensor(image, operator):
    # Lazy imports keep numerical geometry/backend checks available without torch.
    import torch

    class ProjectionFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, backend):
            ctx.backend = backend
            ctx.device = inputs.device
            ctx.dtype = inputs.dtype
            if inputs.is_cuda:
                backend.set_gpu_index(inputs.device.index)
            values = backend.apply_numpy(inputs.detach().cpu().numpy())
            return torch.from_numpy(values).to(device=inputs.device, dtype=inputs.dtype)

        @staticmethod
        def backward(ctx, gradient):
            if ctx.device.type == 'cuda':
                ctx.backend.set_gpu_index(ctx.device.index)
            values = ctx.backend.apply_numpy(gradient.detach().cpu().numpy(), adjoint=True)
            return torch.from_numpy(values).to(device=ctx.device, dtype=ctx.dtype), None

    return ProjectionFunction.apply(image, operator)
