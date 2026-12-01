"""Ordinary ASTRA CUDA Ram-Lak FBP for restored physical line integrals."""
import numpy as np
from Utils.ctGeometry import astra_geometries


class SSRFBP:
    def __init__(self, geo, gpu_index=0, astra_module=None):
        if geo['mode'] not in ('parallel', 'fanflat'):
            raise ValueError('SSR FBP supports parallel and fanflat geometries')
        if (geo['nVoxelX'] != geo['nVoxelY'] or geo['dVoxelX'] <= 0 or
                not np.isclose(geo['dVoxelX'], geo['dVoxelY'])):
            raise ValueError('SSR FBP requires positive square pixels on a square grid')
        if astra_module is None:
            import astra as astra_module
        self.astra = astra_module
        if not self.astra.use_cuda():
            raise RuntimeError('The SSR reconstruction adapter requires ASTRA CUDA')
        self.length_unit = float(geo['dVoxelX'])
        reference = dict(geo)
        for key in ('sVoxelX', 'sVoxelY', 'dVoxelX', 'dVoxelY', 'sDetecU', 'dDetecU',
                    'DSO', 'DSD', 'DOD', 'offOriginX', 'offOriginY'):
            if key in reference:
                reference[key] /= self.length_unit
        self.volume, self.projection = astra_geometries(reference, self.astra)
        self.shape = (geo['views'], geo['nDetecU'])
        self._data, self._algorithm = [], None
        try:
            self.sino_id = self.astra.data2d.create('-sino', self.projection, 0)
            self._data.append(self.sino_id)
            self.vol_id = self.astra.data2d.create('-vol', self.volume, 0)
            self._data.append(self.vol_id)
            cfg = self.astra.astra_dict('FBP_CUDA')
            cfg.update(ProjectionDataId=self.sino_id, ReconstructionDataId=self.vol_id,
                       FilterType='ram-lak', option={'GPUindex': gpu_index})
            self._algorithm = self.astra.algorithm.create(cfg)
        except Exception:
            self.close()
            raise

    def reconstruct(self, line_integrals):
        p = np.asarray(line_integrals, dtype=np.float64)
        if p.shape != self.shape or not np.isfinite(p).all():
            raise ValueError('Restored sinogram does not match the FBP acquisition geometry')
        self.astra.data2d.store(self.sino_id, np.ascontiguousarray(p/self.length_unit, dtype=np.float32))
        self.astra.data2d.store(self.vol_id, 0)
        self.astra.algorithm.run(self._algorithm)
        image = self.astra.data2d.get(self.vol_id)
        if not np.isfinite(image).all():
            raise RuntimeError('ASTRA FBP produced a nonfinite image')
        return image

    def close(self):
        if self._algorithm is not None:
            self.astra.algorithm.delete(self._algorithm)
            self._algorithm = None
        while self._data:
            self.astra.data2d.delete(self._data.pop())
