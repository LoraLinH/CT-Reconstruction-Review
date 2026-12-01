"""Shared ASD-POCS controls for both command-line entry points."""
import argparse
import math


def finite_nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('Must be finite and nonnegative')
    return value


def add_asd_options(parser, positive_int, nonnegative_int):
    group = parser.add_argument_group('ASD-POCS (GPU SART or CPU ART, no training)')
    group.add_argument('--asd-backend', choices=('cuda', 'cpu'), default='cuda')
    group.add_argument('--asd-gpu-index', type=nonnegative_int, default=0,
                       help='Logical CUDA device index after CUDA_VISIBLE_DEVICES')
    group.add_argument('--asd-iterations', type=positive_int, default=100)
    group.add_argument('--asd-tv-steps', type=positive_int, default=20)
    for flag, default in [('alpha', 0.2), ('beta', 1.), ('beta-red', .995),
                          ('alpha-red', .95), ('rmax', .95), ('epsilon-rel', .001),
                          ('beta-min', .001), ('change-tol', 1e-5),
                          ('cosine-tol', .01), ('smoothing', 1e-8)]:
        group.add_argument('--asd-' + flag, type=finite_nonnegative, default=default)
    group.add_argument('--asd-log-every', type=nonnegative_int, default=0)


def validate_asd_options(parser, args):
    if not (args.asd_alpha > 0 and 0 < args.asd_beta <= 1
            and 0 < args.asd_beta_red <= 1 and 0 < args.asd_alpha_red < 1
            and 0 < args.asd_rmax < 1 and args.asd_beta_min < args.asd_beta
            and 0 <= args.asd_cosine_tol < 1 and args.asd_smoothing > 0):
        parser.error('Invalid ASD-POCS parameters: alpha/smoothing > 0; beta/beta-red in (0,1]; '
                     'alpha-red/rmax in (0,1); beta-min < beta; cosine-tol in [0,1)')


def asd_settings(args):
    return {key[4:]: value for key, value in vars(args).items()
            if key.startswith('asd_') and key not in ('asd_backend', 'asd_gpu_index')}


def forward_asd_options(args):
    result = ['--asd-backend', args.asd_backend, '--asd-gpu-index', str(args.asd_gpu_index)]
    for key, value in asd_settings(args).items():
        result.extend(['--asd-' + key.replace('_', '-'), str(value)])
    return result
