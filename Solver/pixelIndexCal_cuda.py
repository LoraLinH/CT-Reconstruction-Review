"""Generate backprojection indices without PyCUDA or a local CUDA compiler.

The original public function name and CPU float32 tensor return format are
retained for main.py and generate_indices.py.
"""
import math
import numpy as np


def computeDeltasCube(geo, alpha):
    # Get coords of Img(0,0)
    P0 = {'x': -(geo['sVoxelX']/2 - geo['dVoxelX']/2) + geo['offOriginX'], 
          'y': -(geo['sVoxelY']/2 - geo['dVoxelY']/2) + geo['offOriginY']}
    
    # Get coors from next voxel in each direction
    Px0 = {'x': P0['x'] + geo['dVoxelX'], 'y': P0['y']}
    Py0 = {'x': P0['x'], 'y': P0['y'] + geo['dVoxelY']}
    
    P = {'x': P0['x'] *math.cos(alpha)-P0['y'] *math.sin(alpha),
         'y': P0['x'] *math.sin(alpha)+P0['y'] *math.cos(alpha)}

    Px = {'x': Px0['x'] *math.cos(alpha)-Px0['y'] *math.sin(alpha),
          'y': Px0['x'] *math.sin(alpha)+Px0['y'] *math.cos(alpha)}

    Py = {'x': Py0['x'] *math.cos(alpha)-Py0['y'] *math.sin(alpha),
          'y': Py0['x'] *math.sin(alpha)+Py0['y'] *math.cos(alpha)}

    # Scale coords so detector pixels are 1x1
    Px['y'] = Px['y']/geo['dDetecU']
    P['y']  = P['y']/geo['dDetecU']
    Py['y'] = Py['y']/geo['dDetecU']

    # Compute unit vector of change between voxels
    deltaX ={'x': Px['x']-P['x'], 'y': Px['y']-P['y']}
    deltaY ={'x': Py['x']-P['x'], 'y': Py['y']-P['y']}

    return P, deltaX, deltaY



def pixel_indices_numpy(geo):
    """Compute one view at a time; flatten in (x, y, extent, view) order."""
    if geo['mode'] not in ['parallel', 'fanflat']:
        raise ValueError('Unsupported geometry mode: {}'.format(geo['mode']))
    extent = geo['extent']
    if extent not in [1, 2, 3]:
        raise ValueError('extent must be 1, 2, or 3')
    nx, ny, views = geo['nVoxelX'], geo['nVoxelY'], geo['views']
    if min(nx, ny, views) <= 0 or geo['nDetecU'] < 3:
        raise ValueError('Geometry requires positive grid/view sizes and at least 3 detector bins')
    indices = np.empty((nx, ny, extent, views), dtype=np.float32)
    weights = np.empty_like(indices)
    x = np.arange(nx, dtype=np.float64)[:, None]
    y = np.arange(ny, dtype=np.float64)[None, :]
    real_x = -geo['sVoxelX'] / 2 + geo['dVoxelX'] / 2 + x * geo['dVoxelX']
    real_y = -geo['sVoxelY'] / 2 + geo['dVoxelY'] / 2 + y * geo['dVoxelY']
    angles = np.linspace(geo['start_angle'], geo['end_angle'], views, endpoint=False)
    for view, angle in enumerate(angles):
        alpha = -angle
        origin, dx, dy = computeDeltasCube(geo, alpha)
        px = origin['x'] + x * dx['x'] + y * dy['x']
        py = origin['y'] + x * dx['y'] + y * dy['y']
        source_y = py if geo['mode'] == 'parallel' else 0.0
        detector_y = (py - source_y) * (-geo['DSD'] / (px - geo['DSO'])) + source_y
        if geo['mode'] == 'parallel':
            rows = (nx / 2 - .5 - x) * geo['dVoxelY'] + geo['offOriginY']
            cols = (y - ny / 2 + .5) * geo['dVoxelX'] + geo['offOriginX']
            detector_y = (cols * math.cos(angle) + rows * math.sin(angle)) / geo['dDetecU']
        detector_index = np.clip(detector_y + geo['nDetecU'] / 2 - 0.5,
                                 1, geo['nDetecU'] - 2)
        central_index = detector_index + geo['nDetecU'] * view
        weight = ((geo['DSO'] + real_y * math.sin(alpha) - real_x * math.cos(alpha)) / geo['DSO']) ** -2
        if geo['mode'] == 'parallel':
            weight = np.ones_like(weight)
        if extent == 1:
            indices[:, :, 0, view] = central_index
        elif extent == 2:
            # The old kernel left exact half-bin neighbors uninitialized.
            # Choose the right neighbor deterministically in this tie case.
            offset = np.where(detector_index - np.floor(detector_index) > 0.5, -1.0, 1.0)
            indices[:, :, 0, view] = central_index + offset
            indices[:, :, 1, view] = central_index
        else:
            for neighbor, offset in enumerate([-1, 0, 1]):
                indices[:, :, neighbor, view] = central_index + offset
        weights[:, :, :, view] = weight[:, :, None] / extent
    return indices.reshape(-1), weights.reshape(-1)


def PixelIndexCal_cuda(geo):
    import torch
    indices, weights = pixel_indices_numpy(geo)
    return torch.from_numpy(indices), torch.from_numpy(weights)
