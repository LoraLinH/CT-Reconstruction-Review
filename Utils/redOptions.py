"""Shared controls for the dual-domain RED variants."""
import argparse
import math


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('Must be finite and positive')
    return value


def add_red_options(parser, positive_int):
    group = parser.add_argument_group('Dual-domain RED-CNN')
    group.add_argument('--red-channels', type=positive_int, default=96)
    group.add_argument('--red-sino-scale', type=positive_float, default=10.)
    group.add_argument('--red-image-scale', type=positive_float, default=.02)
    group.add_argument('--red-no-checkpoint', action='store_true',
                       help='Disable RED activation recomputation (uses more memory)')
    group.add_argument('--red-l-only-epochs', type=int, default=2,
                       help='RED-L: freeze both RED networks and train only L after FBP warmup (default: 2)')
    interpolation = group.add_mutually_exclusive_group()
    interpolation.add_argument('--red-l-direct', action='store_true',
                       help='Legacy alias: RED-L now always uses FBP warmup then direct learned interpolation')
    interpolation.add_argument('--red-l-fixed', action='store_true',
                       help='Legacy alias: RED-L now always uses FBP warmup then direct learned interpolation')
    group.add_argument('--init-from-red', help='RED/RED-L: fine-tune a compatible checkpoint with a new optimizer')


def forward_red_options(args):
    result = []
    for key in ('red_channels', 'red_sino_scale', 'red_image_scale', 'red_l_only_epochs'):
        result += ['--' + key.replace('_', '-'), str(getattr(args, key))]
    if args.red_no_checkpoint:
        result += ['--red-no-checkpoint']
    if args.red_l_direct:
        result += ['--red-l-direct']
    if args.red_l_fixed:
        result += ['--red-l-fixed']
    if args.init_from_red:
        result += ['--init-from-red', args.init_from_red]
    return result


def validate_red_options(parser, args, model):
    if args.red_l_only_epochs < 0:
        parser.error('--red-l-only-epochs must be nonnegative')
    if (args.red_l_direct or args.red_l_fixed) and model != 'RED_L':
        parser.error('--red-l-direct/--red-l-fixed require RED-L')
    if args.init_from_red and (model not in ('RED', 'RED_L') or not args.is_train or args.reload_model):
        parser.error('--init-from-red requires RED/RED-L training without --test or --reload-model')
