"""Paper-era v1.0 MR-FBP, executed from the pinned author sources."""
import time
import numpy as np
from Solver.mrFBPReference import execute_reference, load_reference


def exponential_filter_basis(detectors, linear_bins=2):
    """Diagnostic helper: author's actual frequency-domain LogSymReductor."""
    if detectors < 1 or linear_bins < 0:
        raise ValueError('Invalid detector count/nlinear')
    size = (1 << (2*detectors-1).bit_length())//2 + 1
    ref = load_reference(None)
    basis = ref.reductors.LogSymReductor(size, size, nLinear=linear_bins)
    return np.arange(size), basis.filters.T.copy()


def filter_sinogram(sinogram, frequency_filter, frequencies):
    """Diagnostic zero-padded Fourier filtering; production uses author FBP_CUDA."""
    p = np.asarray(sinogram)
    nfft = 1 << (2*p.shape[1]-1).bit_length()
    filt = np.asarray(frequency_filter)
    if filt.shape != (nfft//2+1,) or not np.array_equal(frequencies, np.arange(len(filt))):
        raise ValueError('Expected the original half-spectrum filter')
    return np.fft.irfft(np.fft.rfft(p, n=nfft, axis=-1)*filt, n=nfft, axis=-1)[..., :p.shape[1]]


def solve_mr_fbp(measured, operator, linear_bins=2, rcond=None, source_options=None,
                 output_support='full'):
    if output_support not in ('circle', 'full'):
        raise ValueError('MR-FBP output support must be circle or full')
    since = time.perf_counter()
    rectangular = operator.geo['mode'] == 'fanflat' and output_support == 'full'
    record = execute_reference(measured, operator, linear_bins, rcond, source_options,
                               matrix_support='rectangle' if rectangular else 'circle')
    image, instance = record['image'], record['instance']
    raw_image = image
    if output_support == 'circle':
        image = raw_image.copy()
        image[instance.outCircle] = 0
    coefficients, _, rank, singular = record['result']
    a, b = record['matrix'], record['rhs']
    predicted = np.asarray(operator.forward_numpy(image), dtype=np.float64)
    target = np.asarray(measured, dtype=np.float64)
    residual = float(np.linalg.norm(predicted-target))
    norm = float(np.linalg.norm(target))
    raw_predicted = (np.asarray(operator.forward_numpy(raw_image), dtype=np.float64)
                     if output_support == 'circle' else predicted)
    raw_residual = float(np.linalg.norm(raw_predicted-target))
    system_residual = float(np.linalg.norm(a@coefficients-b))
    report = dict(implementation='v1_0_fan_rectangle' if rectangular else 'official_v1_0', source_tag=record['metadata']['tag'],
                  source_commit=record['metadata']['commit'],
                  source_sha256=record['metadata']['files']['mrfbp/Reconstructor.py']['sha256'],
                  bins=int(instance.reductor.outSize), linear_bins=linear_bins, rank=int(rank),
                  singular_values=singular.tolist(), coefficients=coefficients.tolist(),
                  projection_residual=residual, projection_relative_residual=residual/norm if norm else 0.,
                  linear_system_residual=system_residual,
                  linear_system_relative_residual=system_residual/norm if norm else 0.,
                  raw_projection_relative_residual=raw_residual/norm if norm else 0.,
                  output_support=output_support, author_output_modified=output_support != 'full',
                  author_algorithm_modified=rectangular,
                  matrix_support=record['matrix_support'],
                  raw_image_min=float(raw_image.min()), raw_image_max=float(raw_image.max()),
                  rcond=record['cutoff'], rcond_override=rcond is not None,
                  seconds=time.perf_counter()-since, design_matrix_dtype=str(a.dtype), rhs_dtype=str(b.dtype),
                  design_matrix_mib=a.nbytes/1024.**2, filter_domain='frequency',
                  filter_size=len(record['kernel']), excluded_circle_pixels=int(instance.outCircle.sum()),
                  matrix_columns_circle_masked=not rectangular, final_image_masked=output_support == 'circle',
                  gradient_lambda=record['gradient_lambda'])
    return image, report, dict(frequency=np.arange(len(record['kernel'])),
                                frequency_filter=record['kernel'], coefficients=coefficients)
