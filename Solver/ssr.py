"""2006 La Riviere/Bian/Vargas Poisson PL sinogram restoration, quadratic prior.

The implemented SPS equations (3)-(13) are verified against the authors' 2006
IJBI companion paper (10.1155/IJBI/2006/41380). This is the line-integral PL
branch, not all variants/experiments from TMI (10.1109/TMI.2006.875429).
"""
import time
import numpy as np


class ArrayBackend:
    def __init__(self, device='cpu', gpu_index=0):
        if device not in ('cpu', 'cuda', 'torch-cpu', 'auto'):
            raise ValueError('Unknown SSR compute device')
        self.torch = None
        if device in ('cuda', 'torch-cpu', 'auto'):
            try:
                import torch
            except ImportError:
                if device != 'auto':
                    raise RuntimeError('PyTorch is required for the selected SSR device')
            else:
                if device == 'auto':
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                if device in ('cuda', 'torch-cpu'):
                    if device == 'cuda' and not torch.cuda.is_available():
                        raise RuntimeError('SSR CUDA requested, but PyTorch CUDA is unavailable')
                    self.torch = torch
                    self.device = torch.device('cuda:{}'.format(gpu_index) if device == 'cuda' else 'cpu')
        self.name = str(self.device) if self.torch is not None else 'numpy-cpu'

    def array(self, value):
        if self.torch is None:
            return np.asarray(value, dtype=np.float64).copy()
        return self.torch.as_tensor(value, dtype=self.torch.float64, device=self.device).clone()

    def zeros(self, value):
        return np.zeros_like(value) if self.torch is None else self.torch.zeros_like(value)

    def exp(self, value):
        return np.exp(value) if self.torch is None else self.torch.exp(value)

    def log(self, value):
        return np.log(value) if self.torch is None else self.torch.log(value)

    def lower(self, value, minimum):
        return np.maximum(value, minimum) if self.torch is None else self.torch.clamp(value, min=minimum)

    def sum(self, value, axis=None, keepdims=False):
        if self.torch is None:
            return np.sum(value, axis=axis, keepdims=keepdims)
        return value.sum() if axis is None else value.sum(dim=axis, keepdim=keepdims)

    def scalar(self, value):
        return float(value) if self.torch is None else float(value.detach().cpu().item())

    def numpy(self, value):
        return np.asarray(value).copy() if self.torch is None else value.detach().cpu().numpy().copy()


class DetectorBlur:
    """Edge-extended detector blur and exact transpose, including edge sums."""
    def __init__(self, kernel=(1.,), backend=None):
        self.kernel = np.asarray(kernel, dtype=np.float64)
        if (self.kernel.ndim != 1 or self.kernel.size % 2 != 1 or not self.kernel.size or
                not np.isfinite(self.kernel).all() or (self.kernel < 0).any() or
                not np.isclose(self.kernel.sum(), 1., rtol=1e-8, atol=1e-10)):
            raise ValueError('Blur kernel must be odd-length, finite, nonnegative and sum to one')
        self.backend = backend or ArrayBackend('cpu')

    def apply(self, x, transpose=False):
        if x.ndim != 2 or len(self.kernel)//2 >= x.shape[1]:
            raise ValueError('Blur kernel is too wide for the sinogram')
        out = self.backend.zeros(x)
        center = len(self.kernel)//2
        for k, weight in enumerate(self.kernel):
            weight = float(weight)
            if not weight:
                continue
            shift = k-center
            if shift == 0:
                out += weight*x
            elif shift > 0:
                if transpose:
                    out[:, shift:] += weight*x[:, :-shift]
                    out[:, -1:] += weight*self.backend.sum(x[:, -shift:], axis=1, keepdims=True)
                else:
                    out[:, :-shift] += weight*x[:, shift:]
                    out[:, -shift:] += weight*x[:, -1:]
            else:
                shift = -shift
                if transpose:
                    out[:, :-shift] += weight*x[:, shift:]
                    out[:, :1] += weight*self.backend.sum(x[:, :shift], axis=1, keepdims=True)
                else:
                    out[:, shift:] += weight*x[:, :-shift]
                    out[:, :shift] += weight*x[:, :1]
        return out


def quadratic_penalty(line_integrals, backend=None):
    """Open-boundary four-neighbor R, gradient, and SPS curvature 2*degree."""
    xp = backend or ArrayBackend('cpu')
    x = line_integrals
    grad, degree = xp.zeros(x), xp.zeros(x)
    horizontal, vertical = x[:, 1:]-x[:, :-1], x[1:, :]-x[:-1, :]
    grad[:, 1:] += horizontal
    grad[:, :-1] -= horizontal
    grad[1:, :] += vertical
    grad[:-1, :] -= vertical
    degree[:, 1:] += 1
    degree[:, :-1] += 1
    degree[1:, :] += 1
    degree[:-1, :] += 1
    penalty = .5*(xp.sum(horizontal*horizontal)+xp.sum(vertical*vertical))
    return penalty, grad, 2*degree


def _broadcast(value, shape, name, positive=False):
    try:
        a = np.broadcast_to(np.asarray(value, dtype=np.float64), shape).copy()
    except ValueError as error:
        raise ValueError('{} cannot broadcast to the sinogram'.format(name)) from error
    invalid_sign = (a <= 0).any() if positive else (a < 0).any()
    if not np.isfinite(a).all() or invalid_sign:
        raise ValueError('{} must be finite and {}'.format(name, 'positive' if positive else 'nonnegative'))
    return a


def restore_ssr(counts, i0, beta=100., iterations=1000, tolerance=1e-6,
                blur_kernel=(1.,), scatter=0., electronic_std=0., device='cpu', gpu_index=0,
                initial_line_integrals=None):
    """Restore from photon-equivalent measurements; no reference image is used.

With electronic_std>0, the data use the authors' shifted-Poisson approximation.
ADC gain/dark calibration must already have been applied to counts.
"""
    since = time.perf_counter()
    measured = np.asarray(counts, dtype=np.float64)
    if measured.ndim != 2 or min(measured.shape) < 1 or not np.isfinite(measured).all():
        raise ValueError('SSR counts must be a finite nonempty 2D sinogram')
    if (not np.isfinite(beta) or beta < 0 or iterations < 1 or int(iterations) != iterations or
            not np.isfinite(tolerance) or tolerance <= 0 or
            not np.isfinite(electronic_std) or electronic_std < 0):
        raise ValueError('Invalid SSR optimization/noise settings')
    if electronic_std == 0 and (measured < 0).any():
        raise ValueError('Negative counts require a nonzero calibrated electronic noise standard deviation')
    incident = _broadcast(i0, measured.shape, 'I0', positive=True)
    background = _broadcast(scatter, measured.shape, 'scatter')
    statistics = dict(i0_min=float(incident.min()), i0_max=float(incident.max()),
                      scatter_min=float(background.min()), scatter_max=float(background.max()),
                      sinogram_shape=list(measured.shape))
    variance = electronic_std**2
    adjusted = np.maximum(measured+variance, 0.)
    offset = background+variance
    naive = np.maximum(-np.log(np.maximum(measured-background, .5)/incident), 0.)
    if initial_line_integrals is not None:
        initial = np.asarray(initial_line_integrals, dtype=np.float64)
        if initial.shape != measured.shape or not np.isfinite(initial).all() or (initial < 0).any():
            raise ValueError('Initial line integrals must be finite, nonnegative and match the counts')
        naive = initial.copy()
    xp = ArrayBackend(device, gpu_index)
    blur = DetectorBlur(blur_kernel, xp)
    incident, adjusted, offset = xp.array(incident), xp.array(adjusted), xp.array(offset)
    x = xp.array(naive)
    curvature = incident*blur.apply(xp.array(np.ones(measured.shape)), transpose=True)
    _, _, prior_curvature = quadratic_penalty(x, xp)
    denominator = xp.lower(curvature+beta*prior_curvature, np.finfo(np.float64).tiny)

    def evaluate(z, gradient=False):
        transmission = incident*xp.exp(-z)
        mean = xp.lower(blur.apply(transmission)+offset, np.finfo(np.float64).tiny)
        penalty, prior_grad, _ = quadratic_penalty(z, xp)
        value = xp.scalar(xp.sum(mean-adjusted*xp.log(mean))+beta*penalty)
        if not gradient:
            return value
        grad = transmission*blur.apply(adjusted/mean-1., transpose=True)+beta*prior_grad
        return value, grad

    value = evaluate(x)
    history = [value]
    converged, backtracks, relative_step = False, 0, None
    for step in range(iterations):
        _, grad = evaluate(x, gradient=True)
        update, scale = grad/denominator, 1.
        while True:
            candidate = xp.lower(x-scale*update, 0.)
            candidate_value = evaluate(candidate)
            if np.isfinite(candidate_value) and candidate_value <= value+1e-12*max(1., abs(value)):
                break
            scale *= .5
            backtracks += 1
            if scale < 2.**-30:
                raise RuntimeError('SSR surrogate failed to decrease the specified objective')
        diff = candidate-x
        relative_step = np.sqrt(xp.scalar(xp.sum(diff*diff))/max(xp.scalar(xp.sum(x*x)), 1e-30))
        x, value = candidate, candidate_value
        history.append(value)
        if relative_step <= tolerance:
            converged = True
            break
    output = xp.numpy(x)
    if not np.isfinite(output).all():
        raise RuntimeError('SSR produced nonfinite line integrals')
    report = dict(implementation='ssr2006_pl_quadratic_sps',
                  target_paper_doi='10.1109/TMI.2006.875429',
                  verified_equation_source_doi='10.1155/IJBI/2006/41380',
                  verified_equations=[3, 4, 6, 7, 9, 10, 13],
                  branch='PL line-integral domain; external beam-hardening LUT or identity map',
                  beta=beta, requested_iterations=iterations, iterations=len(history)-1,
                  convergence='relative iterate change', converged=converged, relative_step=relative_step,
                  objective_initial=history[0], objective_final=history[-1], objective_history=history,
                  objective_nonincreasing=bool(np.all(np.diff(history) <= 1e-10*max(1., abs(history[0])))),
                  backtracking_steps=backtracks, device=xp.name, dtype='float64',
                  likelihood='Poisson' if variance == 0 else 'shifted-Poisson approximation',
                  electronic_std=electronic_std, blur_kernel=list(map(float, blur_kernel)),
                  initialization='provided line integrals' if initial_line_integrals is not None else 'count-derived log',
                  blur_boundary='detector-edge extension with exact transpose',
                  penalty='quadratic four-neighbor', angle_boundary='open',
                  curvature='I0 * B.T(1) + 2*beta*degree',
                  input_min=float(measured.min()), input_max=float(measured.max()),
                  output_min=float(output.min()), output_max=float(output.max()),
                  seconds=time.perf_counter()-since)
    report.update(statistics)
    return output, report


class BeamHardeningLUT:
    """Measured monotone single-material calibration; identity when none exists."""
    def __init__(self, path=None):
        self.path = path
        self.mono, self.poly = None, None
        if path is not None:
            with np.load(path, allow_pickle=False) as data:
                self.mono, self.poly = np.array(data['mono'], dtype=float), np.array(data['poly'], dtype=float)
            if (self.mono.ndim != 1 or self.mono.shape != self.poly.shape or len(self.mono) < 2 or
                    not np.isfinite(self.mono).all() or not np.isfinite(self.poly).all() or
                    np.any(np.diff(self.mono) <= 0) or np.any(np.diff(self.poly) <= 0) or
                    self.mono[0] != 0 or self.poly[0] != 0):
                raise ValueError('LUT needs strictly increasing mono/poly arrays starting at zero')

    def apply(self, x, inverse=False):
        x = np.asarray(x, dtype=np.float64)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError('Calibration requires finite nonnegative line integrals')
        if self.mono is None:
            return x.copy()
        source, target = (self.poly, self.mono) if inverse else (self.mono, self.poly)
        if x.max() > source[-1]:
            raise ValueError('Line integrals exceed the measured LUT; extrapolation is disabled')
        return np.interp(x, source, target)


def simulate_counts(line_integrals, i0=2.5e5, seed=42, blur_kernel=(1.,),
                    scatter=0., electronic_std=0., calibration=None):
    p = np.asarray(line_integrals, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or min(p.shape) < 1:
        raise ValueError('Expected finite nonempty 2D line integrals')
    if electronic_std < 0 or not np.isfinite(electronic_std):
        raise ValueError('Electronic standard deviation must be nonnegative')
    incident = _broadcast(i0, p.shape, 'I0', positive=True)
    background = _broadcast(scatter, p.shape, 'scatter')
    tau = (calibration or BeamHardeningLUT()).apply(np.maximum(p, 0.))
    mean = DetectorBlur(blur_kernel).apply(incident*np.exp(-tau))+background
    rng = np.random.default_rng(seed)
    counts = rng.poisson(mean).astype(np.float64)
    if electronic_std:
        counts += rng.normal(0., electronic_std, p.shape)
    return counts, dict(acquisition='simulated photon measurements from reprojected images',
                        seed=int(seed), i0_min=float(incident.min()), i0_max=float(incident.max()),
                        scatter_min=float(background.min()), scatter_max=float(background.max()),
                        electronic_std=electronic_std, negative_input_line_integrals_clamped=int((p < 0).sum()))
