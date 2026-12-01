"""Shared ASTRA geometry for measured data and LEARN's forward operator."""
import numpy as np


def astra_geometries(geo, astra):
    volume = astra.create_vol_geom(
        geo['nVoxelY'], geo['nVoxelX'],
        -geo['sVoxelY'] / 2 + geo['offOriginY'], geo['sVoxelY'] / 2 + geo['offOriginY'],
        -geo['sVoxelX'] / 2 + geo['offOriginX'], geo['sVoxelX'] / 2 + geo['offOriginX'])
    if geo['mode'] == 'parallel':
        projection = astra.create_proj_geom('parallel', geo['dDetecU'], geo['nDetecU'],
            np.linspace(geo['start_angle'], geo['end_angle'], geo['views'], endpoint=False))
        return volume, projection
    projection = astra.create_proj_geom(
        geo['mode'], geo['dDetecU'], geo['nDetecU'],
        np.linspace(geo['start_angle'], geo['end_angle'], geo['views'], endpoint=False),
        geo['DSO'], geo['DOD'])
    return volume, projection
