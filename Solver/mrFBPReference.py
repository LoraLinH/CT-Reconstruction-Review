"""Run the paper-era official PyMR-FBP v1.0 with minimal Python 3 API shims."""
import builtins
import hashlib
import json
from pathlib import Path
import types
import numpy as np

SOURCE_DIR = Path(__file__).resolve().parents[1] / 'third_party' / 'pymrfbp' / 'v1_0'


def load_reference(astra_module, gpu_index=0):
    metadata = json.loads((SOURCE_DIR/'UPSTREAM.json').read_text())
    sources = {}
    for name, entry in metadata['files'].items():
        data = (SOURCE_DIR/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise RuntimeError('Author v1.0 checksum mismatch: '+name)
        sources[name] = data.decode('utf-8')

    class NumpyLegacy:
        float = float
        def __getattr__(self, name):
            return getattr(np, name)

    class AstraDevice:
        def __init__(self):
            self.configurations = {}
            self.algorithm = types.SimpleNamespace(create=self.create_algorithm,
                run=self.run_algorithm, delete=self.delete_algorithm)
        def __getattr__(self, name):
            return getattr(astra_module, name)
        def astra_dict(self, name):
            cfg = astra_module.astra_dict(name)
            cfg.setdefault('option', {})['GPUindex'] = gpu_index
            return cfg
        def create_algorithm(self, cfg):
            identifier = astra_module.algorithm.create(cfg)
            self.configurations[identifier] = dict(cfg)
            return identifier
        def run_algorithm(self, identifier, *args):
            cfg = self.configurations[identifier]
            if cfg['type'] == 'FP_CUDA':
                # Modern ASTRA adds FP results into its target. The paper's W*x
                # must be a fresh linear projection, not old sinogram + W*x.
                astra_module.data2d.store(cfg['ProjectionDataId'], 0)
            return astra_module.algorithm.run(identifier, *args)
        def delete_algorithm(self, identifier):
            astra_module.algorithm.delete(identifier)
            self.configurations.pop(identifier, None)

    modules = {}
    original_import = builtins.__import__

    def source_import(name, *args, **kwargs):
        if name == 'Reductors':
            return modules['Reductors']
        if name == 'astra':
            return AstraDevice()
        return original_import(name, *args, **kwargs)

    def compile_module(name, relative):
        source = sources[relative]
        if name == 'ASTRAProjector':
            old = 'self.filterSize = nexpow/2 +1'
            if source.count(old) != 1:
                raise RuntimeError('Unexpected v1.0 integer-division location')
            source = source.replace(old, 'self.filterSize = nexpow//2 +1')
        if name == 'Reconstructor':
            source = source.replace('if cSinogram==None:', 'if cSinogram is None:')
        if name == 'Reductors':
            source = source.replace('(fpSize-1)/2', '(fpSize-1)//2')
        module = types.ModuleType('_pinned_v10_'+name)
        module.__dict__.update(__builtins__=dict(vars(builtins), __import__=source_import), xrange=range)
        exec(compile(source, str(SOURCE_DIR/relative), 'exec'), module.__dict__)
        if name == 'ASTRAProjector':
            module.np = NumpyLegacy()  # np.float alias removed by modern NumPy.
        modules[name] = module
        return module

    reductors = compile_module('Reductors', 'mrfbp/Reductors.py')
    reconstructors = compile_module('Reconstructor', 'mrfbp/Reconstructor.py')
    projectors = compile_module('ASTRAProjector', 'mrfbp/ASTRAProjector.py')
    return types.SimpleNamespace(reductors=reductors, reconstructors=reconstructors,
        projector_class=projectors.ASTRAProjector2D, astra_api=projectors.at, metadata=metadata)


def execute_reference(measured, operator, linear_bins=2, rcond=None, source_options=None,
                      matrix_support='circle'):
    if matrix_support not in ('circle', 'rectangle'):
        raise ValueError('MR-FBP matrix support must be circle or rectangle')
    p = np.asarray(measured)
    if p.ndim != 2 or not p.size or not np.isfinite(p).all():
        raise ValueError('MR-FBP requires a finite nonempty sinogram')
    if linear_bins < 0 or (rcond is not None and (not np.isfinite(rcond) or rcond < 0)):
        raise ValueError('Invalid nlinear/rcond')
    options = dict(source_options or {})
    if options.get('reg_wav') is not None:
        raise ValueError('Wavelet regularization is not in the 2014 v1.0 implementation')
    gradient = options.get('reg_grad')
    if gradient is not None and (not np.isfinite(gradient) or gradient <= 0):
        raise ValueError('Author gradient lambda must be positive')
    if gradient is not None and operator.P.nDet != operator.P.recSize:
        raise ValueError('Original v1.0 MR-FBPGM assumes detector count equals image width')
    cls = (operator.reference.reconstructors.Reconstructor if gradient is None else
           operator.reference.reconstructors.ReconstructorGradient)
    reductor = operator.reference.reductors.LogSymReductor(
        operator.P.filterSize, operator.P.filterSize, nLinear=linear_bins)
    instance = cls(operator.P, reductor=reductor)
    if matrix_support == 'rectangle':
        # Keep the pinned source untouched. Its mask assignments become no-ops
        # for BOTH projection columns and optional gradient rows.
        instance.outCircle[:] = False
    record = {}
    cutoff = -1 if rcond is None else rcond

    def observe(a, b):
        result = np.linalg.lstsq(a, b, rcond=cutoff)
        record.update(matrix=a.copy(), rhs=b.copy(), result=result)
        return result

    scope = dict(cls.reconstruct.__globals__, na=types.SimpleNamespace(lstsq=observe))
    reconstruct = types.FunctionType(cls.reconstruct.__code__, scope, cls.reconstruct.__name__,
                                     cls.reconstruct.__defaults__)
    call = types.MethodType(reconstruct, instance)
    image = call(p) if gradient is None else call(p, gradient)
    if not np.isfinite(image).all():
        raise ValueError('Official MR-FBP produced a nonfinite image')
    record.update(instance=instance, image=image.copy(), kernel=instance.f.copy(),
                  cutoff=cutoff, metadata=operator.reference.metadata, gradient_lambda=gradient,
                  matrix_support=matrix_support)
    return record
