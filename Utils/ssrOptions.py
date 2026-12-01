"""SSR 2006 acquisition/model parameters, shared by main and main_sparse."""
import argparse
import math


def finite_nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('Must be finite and nonnegative')
    return value


def finite_positive(value):
    value = finite_nonnegative(value)
    if value == 0:
        raise argparse.ArgumentTypeError('Must be positive')
    return value


SSR_KEYS = ('input', 'i0', 'beta', 'iterations', 'tolerance', 'seed', 'scatter',
            'electronic_std', 'blur_kernel', 'bh_lut', 'device', 'gpu_index')


def add_ssr_options(parser, positive_int, nonnegative_int, allow_simulation=False):
    g = parser.add_argument_group('SSR 2006: Poisson PL + quadratic penalty, then ordinary FBP')
    g.add_argument('--ssr-input', choices=('poisson', 'log-surrogate') if allow_simulation else ('log-surrogate',),
                   default='poisson' if allow_simulation else 'log-surrogate',
                   help='Main entry points use existing image projections without additional random noise')
    g.add_argument('--ssr-i0', type=finite_positive, default=2.5e5)
    g.add_argument('--ssr-beta', type=finite_nonnegative, default=100.)
    g.add_argument('--ssr-iterations', type=positive_int, default=1000)
    g.add_argument('--ssr-tolerance', type=finite_positive, default=1e-6)
    g.add_argument('--ssr-seed', type=nonnegative_int, default=42,
                   help='Only used by the separate synthetic verifier; no RNG is used in the main SSR pipeline')
    g.add_argument('--ssr-scatter', type=finite_nonnegative, default=0.)
    g.add_argument('--ssr-electronic-std', type=finite_nonnegative, default=0.)
    g.add_argument('--ssr-blur-kernel', nargs='+', type=finite_nonnegative, default=[1.])
    g.add_argument('--ssr-bh-lut', help='Optional calibrated NPZ with increasing mono/poly line-integral arrays')
    g.add_argument('--ssr-device', choices=('auto', 'cpu', 'cuda'), default='auto',
                   help='Restoration compute device; FBP uses ASTRA CUDA in both geometries')
    g.add_argument('--ssr-gpu-index', type=nonnegative_int, default=0)


def validate_ssr_options(parser, args):
    selected = getattr(args, 'model', None) == 'SSR' or getattr(args, 'method', None) == 'ssr'
    if not selected:
        return
    kernel = args.ssr_blur_kernel
    if len(kernel) % 2 != 1 or not math.isclose(sum(kernel), 1., rel_tol=1e-8, abs_tol=1e-10):
        parser.error('--ssr-blur-kernel must have odd length and sum to one')
    if getattr(args, 'checkpoint', None):
        parser.error('SSR is evaluation-only and has no learned checkpoint')
    if args.ssr_input != 'log-surrogate':
        parser.error('SSR in main/main_sparse does not simulate acquisition noise; use verify_ssr.py for simulation')
    if args.ssr_input == 'log-surrogate' and (kernel != [1.] or args.ssr_scatter or
                                            args.ssr_electronic_std or args.ssr_bh_lut):
        parser.error('log-surrogate cannot infer blur/scatter/electronic/beam-hardening calibration; '
                     'use the separate verify_ssr.py script for simulated acquisition experiments')


def ssr_settings(args):
    return {key: getattr(args, 'ssr_'+key) for key in SSR_KEYS}


def forward_ssr_options(args):
    command = []
    for key in SSR_KEYS:
        value = getattr(args, 'ssr_'+key)
        if value is None:
            continue
        command.append('--ssr-'+key.replace('_', '-'))
        if isinstance(value, list):
            command.extend(map(str, value))
        else:
            command.append(str(value))
    return command


def ssr_folder(args):
    return 'ssr_{}_{}_i0{:g}_b{:g}'.format(args.geometry, args.ssr_input, args.ssr_i0, args.ssr_beta)
