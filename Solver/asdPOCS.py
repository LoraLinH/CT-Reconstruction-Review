"""2D adaptation of Sidky & Pan (2008), Section 2.4.2.

Zero initialization, sequential ray ART, positivity after each ART sweep,
normalized TV descent, persistent adaptive TV distance, and POCS output.
TV uses backward differences with zero normal derivative at image boundaries.
The small TV smoothing parameter is a numerical adaptation; no TV line search
or positivity projection is inserted into the original descent loop.
"""
import time
import numpy as np


def _is_tensor(x):
    return hasattr(x, 'device') and hasattr(x, 'detach')


def _norm(x):
    if _is_tensor(x):
        import torch
        return float(torch.norm(x).item())
    return float(np.linalg.norm(x.ravel()))


def _copy(x):
    return x.clone() if _is_tensor(x) else x.copy()


def _finite(x):
    if _is_tensor(x):
        import torch
        return bool(torch.isfinite(x).all().item())
    return bool(np.isfinite(x).all())


def tv_value_gradient(image, smoothing=1e-8, compute_value=True):
    """Smoothed isotropic TV and its exact discrete derivative (2D Neumann BC)."""
    tensor = _is_tensor(image)
    if tensor:
        import torch
        x = image
        dy, dx = torch.zeros_like(x), torch.zeros_like(x)
    else:
        x = np.asarray(image)
        dy, dx = np.zeros_like(x), np.zeros_like(x)
    dy[1:, :] = x[1:, :] - x[:-1, :]
    dx[:, 1:] = x[:, 1:] - x[:, :-1]
    squared = dx*dx + dy*dy + smoothing*smoothing
    magnitude = torch.sqrt(squared) if tensor else np.sqrt(squared)
    px, py = dx / magnitude, dy / magnitude
    gradient = px + py
    gradient[:, :-1] -= px[:, 1:]
    gradient[:-1, :] -= py[1:, :]
    value = None
    if compute_value:
        value = float((magnitude - smoothing).double().sum().item()) if tensor else float(
            np.sum(magnitude - smoothing, dtype=np.float64))
    return value, gradient


def solve_asd_pocs(measured, operator, shape, iterations=100, tv_steps=20,
                   alpha=0.2, beta=1.0, beta_red=0.995, alpha_red=0.95,
                   rmax=0.95, epsilon_rel=0.001, beta_min=0.001,
                   change_tol=1e-5, cosine_tol=0.01, smoothing=1e-8,
                   log_every=0):
    """Return last POCS image and diagnostics, never selecting by ground truth.

    epsilon = epsilon_rel * ||measured||_2; it is the paper's absolute tolerance
    expressed relative to the measured norm for reproducibility across slices.
    A hard iteration cap and a feasible/stationary shortcut are engineering
    stopping rules in addition to the paper's masked-gradient cosine criterion.
    """
    if iterations < 1 or tv_steps < 1:
        raise ValueError('iterations and tv_steps must be positive')
    for name, value in dict(alpha=alpha, beta=beta, beta_red=beta_red,
                            alpha_red=alpha_red, rmax=rmax, epsilon_rel=epsilon_rel,
                            beta_min=beta_min, change_tol=change_tol,
                            cosine_tol=cosine_tol, smoothing=smoothing).items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(name + ' must be finite and nonnegative')
    if not (alpha > 0 and 0 < beta <= 1 and 0 < beta_red <= 1
            and 0 < alpha_red < 1 and 0 < rmax < 1 and smoothing > 0
            and beta_min < beta and 0 <= cosine_tol < 1):
        raise ValueError('Invalid ASD-POCS step sizes or stopping parameters')
    tensor = _is_tensor(measured)
    if tensor:
        import torch
        y = measured.detach().float()
    else:
        y = np.asarray(measured, dtype=np.float32)
    if not _finite(y):
        raise ValueError('Measured projections must be finite')
    norm_y = _norm(y)
    scale = max(norm_y, np.finfo(np.float32).tiny)
    epsilon = epsilon_rel * norm_y
    image = torch.zeros(shape, dtype=y.dtype, device=y.device) if tensor else np.zeros(shape, dtype=np.float32)
    previous_output = None
    tv_distance = None
    history = []
    start = time.perf_counter()
    stop_reason = 'max_iterations'
    for iteration in range(iterations):
        before = _copy(image)
        updated = operator.art_sweep(image, y, beta)
        image = updated.clamp_min(0) if tensor else np.maximum(updated, 0).astype(np.float32)
        output = _copy(image)  # paper line 9: final result is after POCS
        residual = operator.forward_numpy(output) - y
        dd = _norm(residual)
        dp = _norm(image - before)
        if tv_distance is None:
            tv_distance = alpha * dp
        tv, tv_gradient = tv_value_gradient(output, smoothing)
        data_gradient = operator.adjoint_numpy(residual)
        # The optimality condition ignores coordinates active at x=0.
        positive = output > 0
        masked_tv = tv_gradient[positive].double() if tensor else tv_gradient[positive].astype(np.float64)
        masked_data = data_gradient[positive].double() if tensor else data_gradient[positive].astype(np.float64)
        product = _norm(masked_tv) * _norm(masked_data)
        dot = float((masked_tv * masked_data).sum().item()) if tensor else float(np.dot(masked_tv, masked_data))
        cosine = float(np.clip(dot / product, -1, 1)) if product > 0 else None
        relative_change = (_norm(output - previous_output) /
                           max(_norm(previous_output), 1e-20)
                           if previous_output is not None else None)
        feasible = dd <= epsilon
        for _ in range(tv_steps):
            _, gradient = tv_value_gradient(image, smoothing, compute_value=False)
            norm_gradient = _norm(gradient)
            if norm_gradient == 0:
                break
            image -= (tv_distance / norm_gradient) * gradient
        dg = _norm(image - output)
        reduce_tv = dg > rmax * dp and dd > epsilon
        history.append(dict(iteration=iteration+1, residual=dd, relative_residual=dd/scale,
                            tv=tv, beta=beta, tv_distance=tv_distance, dp=dp, dg=dg,
                            tv_step_reduced=bool(reduce_tv), cosine=cosine,
                            relative_change=relative_change, feasible=bool(feasible)))
        if reduce_tv:
            tv_distance *= alpha_red
        beta *= beta_red
        if not _finite(image) or not np.isfinite(dd):
            raise FloatingPointError('ASD-POCS produced nonfinite values')
        if log_every and ((iteration+1) % log_every == 0 or iteration == 0):
            print('ASD-POCS {}/{}: rel-residual={:.4e}, TV={:.4e}, beta={:.4e}'.format(
                iteration+1, iterations, dd/scale, tv, beta))
        if feasible and cosine is not None and cosine <= -1 + cosine_tol:
            stop_reason = 'feasible_optimality'
            break
        if feasible and (_norm(tv_gradient) == 0 or
                         relative_change is not None and relative_change <= change_tol):
            stop_reason = 'feasible_stationary'
            break
        if beta < beta_min:
            stop_reason = 'beta_min'
            break
        previous_output = output
    return output, dict(iterations=len(history), stop_reason=stop_reason,
                        constraint_satisfied=history[-1]['feasible'], epsilon=epsilon,
                        elapsed_seconds=time.perf_counter()-start, history=history)


class AstraART:
    """Matched CPU line_fanflat projector with compiled sequential-ray ART.

    No explicit system matrix is built. Lambda is the legacy ASTRA spelling of
    Relaxation, supported by the 1.9-era installation used in this repository.
    Positivity is applied by the solver after the sweep, not per ray.
    """
    def __init__(self, geo):
        from Solver.astraProjection import AstraProjection
        self.projector = AstraProjection(geo, backend='cpu')
        self.geo = geo
        self.astra = self.projector.astra
        self.sino_id = None
        self.image_id = None

    def art_sweep(self, image, measured, beta):
        algorithm = None
        try:
            if self.sino_id is None:
                self.sino_id = self.astra.data2d.create('-sino', self.projector.projection)
            if self.image_id is None:
                self.image_id = self.astra.data2d.create('-vol', self.projector.volume)
            self.astra.data2d.store(self.sino_id, np.ascontiguousarray(measured, dtype=np.float32))
            self.astra.data2d.store(self.image_id, np.ascontiguousarray(image, dtype=np.float32))
            config = self.astra.astra_dict('ART')
            config.update(ProjectorId=self.projector._projector(),
                          ProjectionDataId=self.sino_id, ReconstructionDataId=self.image_id,
                          option={'RayOrder': 'sequential', 'Lambda': float(beta)})
            algorithm = self.astra.algorithm.create(config)
            self.astra.algorithm.run(algorithm, self.geo['views'] * self.geo['nDetecU'])
            return np.array(self.astra.data2d.get(self.image_id), dtype=np.float32, copy=True)
        except Exception:
            self.close()
            raise
        finally:
            if algorithm is not None:
                self.astra.algorithm.delete(algorithm)

    def forward_numpy(self, image):
        return self.projector.forward_numpy(image)

    def adjoint_numpy(self, sinogram):
        return self.projector.adjoint_numpy(sinogram)

    def close(self):
        for name in ('sino_id', 'image_id'):
            identifier = getattr(self, name)
            if identifier is not None:
                self.astra.data2d.delete(identifier)
                setattr(self, name, None)
        self.projector.close()


class AstraSARTCUDA(AstraART):
    """GPU SART sweep and GPU FP/BP, using legacy-compatible host data2d exchange.

    One SART_CUDA iteration updates one view, so a sweep runs exactly views
    iterations. Relaxation applies beta within every view update, not as a
    post-sweep blend. Algorithm is recreated when beta changes. No CPU fallback.
    """
    def __init__(self, geo, gpu_index=0):
        from Solver.astraProjection import AstraProjection
        self.projector = AstraProjection(geo, backend='cuda', gpu_index=gpu_index)
        self.geo, self.astra = geo, self.projector.astra
        self.gpu_index = gpu_index
        self.sino_id = self.image_id = None

    @staticmethod
    def _host(values):
        return values.detach().cpu().numpy() if _is_tensor(values) else values

    @staticmethod
    def _restore(values, like):
        if _is_tensor(like):
            import torch
            return torch.from_numpy(values).to(device=like.device, dtype=like.dtype)
        return values

    def art_sweep(self, image, measured, beta):
        algorithm = None
        try:
            if self.sino_id is None:
                self.sino_id = self.astra.data2d.create('-sino', self.projector.projection)
            if self.image_id is None:
                self.image_id = self.astra.data2d.create('-vol', self.projector.volume)
            self.astra.data2d.store(self.sino_id, np.ascontiguousarray(self._host(measured), dtype=np.float32))
            self.astra.data2d.store(self.image_id, np.ascontiguousarray(self._host(image), dtype=np.float32))
            config = self.astra.astra_dict('SART_CUDA')
            config.update(ProjectionDataId=self.sino_id, ReconstructionDataId=self.image_id,
                          option={'ProjectionOrder': 'sequential', 'Relaxation': float(beta),
                                  'GPUindex': self.gpu_index})
            algorithm = self.astra.algorithm.create(config)
            self.astra.algorithm.run(algorithm, self.geo['views'])
            values = np.array(self.astra.data2d.get(self.image_id), dtype=np.float32, copy=True)
            return self._restore(values, image)
        except Exception as error:
            self.close()
            raise RuntimeError('GPU ASD-POCS SART_CUDA failed. Check the CUDA-enabled ASTRA '
                               'build and GPU index {}.'.format(self.gpu_index)) from error
        finally:
            if algorithm is not None:
                self.astra.algorithm.delete(algorithm)

    def forward_numpy(self, image):
        return self._restore(self.projector.forward_numpy(self._host(image)), image)

    def adjoint_numpy(self, sinogram):
        return self._restore(self.projector.adjoint_numpy(self._host(sinogram)), sinogram)
