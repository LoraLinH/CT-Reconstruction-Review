"""Use the original 2014 ASTRAProjector2D, not a different reconstruction family."""
import numpy as np
from Utils.ctGeometry import astra_geometries
from Solver.mrFBPReference import load_reference


def validate_mrfbp_geometry(geo, backend, fan_model='official'):
    if geo['mode'] not in ('parallel', 'fanflat'):
        raise ValueError('MR-FBP supports parallel and fanflat')
    if backend != 'cuda':
        raise ValueError('The official v1.0 ASTRA projector supports CUDA only')
    if fan_model not in ('official', 'adjoint'):
        raise ValueError('Custom weighted extension removed; use the original author projector')
    if geo['nVoxelX'] != geo['nVoxelY'] or not np.isclose(geo['dVoxelX'], geo['dVoxelY']) or geo['dVoxelX'] <= 0:
        raise ValueError('Original v1.0 requires a square grid with square pixels')


class MRFBPProjection:
    def __init__(self, geo, backend='cuda', gpu_index=0, fan_model='official', astra_module=None):
        if astra_module is None:
            import astra
        else:
            astra = astra_module
        validate_mrfbp_geometry(geo, backend, fan_model)
        self.astra, self.backend, self.geo = astra, backend, geo
        if hasattr(astra, 'use_cuda') and not astra.use_cuda():
            raise RuntimeError('Official v1.0 MR-FBP requires ASTRA CUDA')
        self.gpu_index = gpu_index
        self.length_unit = float(geo['dVoxelX'])
        self.reference_geo = dict(geo)
        for key in ('sVoxelX','sVoxelY','dVoxelX','dVoxelY','dDetecU','sDetecU',
                    'DSO','DSD','DOD','offOriginX','offOriginY'):
            if key in self.reference_geo:
                self.reference_geo[key] /= self.length_unit
        self.image_shape = (geo['nVoxelY'], geo['nVoxelX'])
        self.sinogram_shape = (geo['views'], geo['nDetecU'])
        self.volume, self.projection = astra_geometries(self.reference_geo, astra)
        self.reference = load_reference(astra, gpu_index)
        self.reconstruction_family = 'official_v1_0_FBP_CUDA_frequency_filter'
        self.P = self.reference.projector_class.__new__(self.reference.projector_class)
        try:
            self.reference.projector_class.__init__(self.P, self.projection, self.volume)
        except Exception:
            self.close()
            raise

    def forward_numpy(self, image):
        return self.P.forwProject(np.ascontiguousarray(image, dtype=np.float32))

    def close(self):
        projector = getattr(self, 'P', None)
        if projector is None:
            return
        for name in ('backProjAlgorithm', 'forwProjAlgorithm'):
            identifier = getattr(projector, name, None)
            if identifier is not None:
                self.reference.astra_api.algorithm.delete(identifier)
                setattr(projector, name, None)
        for name in ('filt_id', 'sino_id', 'vol_id', 'outCircle'):
            identifier = getattr(projector, name, None)
            if identifier is not None:
                self.astra.data2d.delete(identifier)
                setattr(projector, name, None)
