"""Uniform full-circle fan-beam angular interpolation (not detector interpolation)."""
import numpy as np


def angular_interpolation_matrix(input_views, output_views, method='cubic'):
    """Return [output_views, input_views] weights for endpoint-exclusive 360° grids.

    Periodic boundary conditions join the final measured angle to angle zero.
    The matrix depends only on the grids; no dense measured data are used.
    """
    if input_views < 3 or output_views < input_views:
        raise ValueError('Require at least 3 input views and output_views >= input_views')
    if method not in ('cubic', 'linear'):
        raise ValueError('Unknown angular interpolation method: ' + method)
    positions = np.arange(output_views, dtype=np.float64) * input_views / output_views
    if method == 'cubic':
        from scipy.interpolate import CubicSpline
        basis = np.eye(input_views, dtype=np.float64)
        periodic_basis = np.concatenate((basis, basis[:1]), axis=0)
        weights = CubicSpline(np.arange(input_views + 1), periodic_basis,
                              axis=0, bc_type='periodic')(positions)
    else:
        left = np.floor(positions).astype(int)
        fraction = positions - left
        weights = np.zeros((output_views, input_views), dtype=np.float64)
        rows = np.arange(output_views)
        weights[rows, left] = 1 - fraction
        weights[rows, (left + 1) % input_views] += fraction
    return weights.astype(np.float32)


def periodic_hermite(values, output_views, method='pchip', alpha=0.5,
                     concatenate=None, where=None, asarray=None):
    """Interpolate [..., angle, detector] arrays on a uniform circular grid.

    NumPy is the default backend; the model supplies torch operations so that
    data-dependent PCHIP slopes are calculated directly on the GPU.
    Slopes are in sample-index units. At every node PCHIP uses cyclic neighbours,
    avoiding the one-sided endpoint slopes of a non-periodic interpolator.
    """
    concatenate = np.concatenate if concatenate is None else concatenate
    where = np.where if where is None else where
    asarray = np.asarray if asarray is None else asarray
    count = values.shape[-2]
    if count < 3 or output_views < count:
        raise ValueError('Require at least 3 input views and output_views >= input_views')
    if method not in ('pchip', 'cubic-hermite'):
        raise ValueError('Unknown Hermite method: ' + method)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must be finite and in [0, 1]')
    following = concatenate((values[..., 1:, :], values[..., :1, :]), -2)
    previous = concatenate((values[..., -1:, :], values[..., :-1, :]), -2)
    before, after = values - previous, following - values
    if method == 'pchip':
        same_sign = ((before > 0) & (after > 0)) | ((before < 0) & (after < 0))
        denominator = where(same_sign, before + after, before * 0 + 1)
        slopes = where(same_sign, 2 * before * after / denominator, before * 0)
    else:
        slopes = alpha * (before + after) / 2
    positions = np.arange(output_views, dtype=np.float64) * count / output_views
    left = np.floor(positions).astype(int)
    right = ((left + 1) % count).tolist()
    t = asarray((positions - left).reshape(output_views, 1))
    left = left.tolist()
    y0, y1 = values[..., left, :], values[..., right, :]
    m0, m1 = slopes[..., left, :], slopes[..., right, :]
    return ((2*t**3 - 3*t**2 + 1)*y0 + (t**3 - 2*t**2 + t)*m0
            + (-2*t**3 + 3*t**2)*y1 + (t**3 - t**2)*m1)
