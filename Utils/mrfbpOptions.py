"""Shared basic MR-FBP controls; evaluation-only, no learned checkpoint."""
import argparse
import math


def nonnegative_float(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('Must be finite and nonnegative')
    return value


def add_mrfbp_options(parser, positive_int, nonnegative_int):
    group = parser.add_argument_group('MR-FBP (Pelt & Batenburg 2014)')
    group.add_argument('--mrfbp-backend', choices=('cuda',), default='cuda',
                       help='Original 2014 ASTRA projector is CUDA-only')
    group.add_argument('--mrfbp-gpu-index', type=nonnegative_int, default=0)
    group.add_argument('--mrfbp-debug', action='store_true',
                       help='Save the first test sample and runtime diagnostics to diagnose reconstruction errors')
    group.add_argument('--mrfbp-linear-bins', type=nonnegative_int, default=2)
    group.add_argument('--mrfbp-rcond', type=nonnegative_float, default=None)
    group.add_argument('--mrfbp-output-support', choices=('circle', 'full'), default=None,
                       help='circle: circular fitting/output; full: rectangular fitting/output for fanflat (legacy parallel: author output)')
    group.add_argument('--mrfbp-reg-grad', type=nonnegative_float, default=None,
                       help='Optional author reg_grad branch (off by default; must be positive)')
    group.add_argument('--mrfbp-reg-wav', type=nonnegative_float, default=None,
                       help='Legacy option: rejected because wavelet regularization is absent from v1.0')
    group.add_argument('--mrfbp-wav-bas', default='haar')
    group.add_argument('--mrfbp-fan-model', choices=('official', 'adjoint'), default='official',
                       help='Original v1.0 only; adjoint is a deprecated compatibility alias, not another algorithm')
    group.add_argument('--mrfbp-fan-extension', action='store_true',
                       help='Deprecated: fanflat is now supported directly; this flag is no longer required')


def forward_mrfbp_options(args):
    result = ['--mrfbp-backend', args.mrfbp_backend, '--mrfbp-gpu-index', str(args.mrfbp_gpu_index),
              '--mrfbp-linear-bins', str(args.mrfbp_linear_bins), '--mrfbp-fan-model', args.mrfbp_fan_model]
    result += ['--mrfbp-output-support', args.mrfbp_output_support]
    if args.mrfbp_debug:
        result += ['--mrfbp-debug']
    if args.mrfbp_rcond is not None:
        result += ['--mrfbp-rcond', str(args.mrfbp_rcond)]
    for key in ('mrfbp_reg_grad', 'mrfbp_reg_wav'):
        if getattr(args, key) is not None:
            result += ['--' + key.replace('_', '-'), str(getattr(args, key))]
    result += ['--mrfbp-wav-bas', args.mrfbp_wav_bas]
    if args.mrfbp_fan_extension:
        result += ['--mrfbp-fan-extension']
    return result


def validate_mrfbp_options(parser, args):
    parallel = (getattr(args, 'model', None) == 'MRFBP_PARALLEL' or
                getattr(args, 'method', None) == 'mrfbp-parallel')
    if args.mrfbp_output_support is None:
        args.mrfbp_output_support = 'full' if parallel or args.geometry == 'fanflat' else 'circle'
    if parallel:
        if args.geometry not in (None, 'parallel'):
            parser.error('The independent --mrfbp-parallel implementation supports parallel geometry only')
        if args.mrfbp_output_support != 'full':
            parser.error('The independent parallel implementation uses the full rectangular support consistently')
        if args.mrfbp_reg_grad is not None or args.mrfbp_reg_wav is not None:
            parser.error('--mrfbp-parallel implements basic MR-FBP without extra regularization')
        if args.mrfbp_fan_extension:
            parser.error('--mrfbp-fan-extension does not apply to the independent parallel version')
    if args.mrfbp_reg_wav is not None:
        parser.error('Wavelet regularization is a later-version feature, not part of the original v1.0 implementation')
    if any(value is not None and value <= 0 for value in (args.mrfbp_reg_grad, args.mrfbp_reg_wav)):
        parser.error('Author regularization weights must be positive when supplied; omit them for basic MR-FBP')
