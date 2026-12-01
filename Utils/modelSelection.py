"""Command-line model selection without importing CUDA or dataset dependencies."""
import argparse
import os
from importlib import import_module
from Utils.asdOptions import add_asd_options, validate_asd_options, asd_settings
from Utils.redOptions import add_red_options, validate_red_options
from Utils.redOptions import positive_float
from Utils.mrfbpOptions import add_mrfbp_options, validate_mrfbp_options
from Utils.ssrOptions import add_ssr_options, validate_ssr_options, ssr_settings, ssr_folder


MODELS = {
    'SSR': ('Model.SSR', 'SSR', False),
    'MRFBP': ('Model.MRFBP', 'MRFBP', False),
    'RED': ('Model.RED', 'RED', True),
    'RED_L': ('Model.RED_L', 'RED_L', True),
    'ASDPOCS': ('Model.ASDPOCS', 'ASDPOCS', False),
    'FBP': ('Model.model_fbp_cuda', 'FBP_CUDA', False),
    'LInFBP_L': ('Model.model_fbp_L', 'FBP_L', True),
    'LEARN': ('Model.LEARN', 'LEARN', True),
    'LEARN_L': ('Model.LEARN_L', 'LEARN_L', True),
}


def model_name(value):
    key = value.lower().replace('-', '_').replace('+', '_')
    aliases = {name.lower(): name for name in MODELS}
    aliases.update({"linfbp":"LInFBP_L","asd":"ASDPOCS","red_linfbp":"RED_L","learn_linfbp":"LEARN_L"})
    if key not in aliases:
        raise argparse.ArgumentTypeError('Unknown model: {}. Choose {}.'.format(value, ', '.join(MODELS)))
    return aliases[key]


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('Must be a positive integer')
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('Must be a nonnegative integer')
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train LInFBP/DICDNet/LEARN or evaluate an FBP reconstruction.')
    parser.add_argument("--model", type=model_name, default="LInFBP_L")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--train', dest='is_train', action='store_true')
    mode.add_argument('--test', dest='is_train', action='store_false')
    parser.set_defaults(is_train=None)
    parser.add_argument('--single-gpu', action='store_true', help='Disable automatic two-GPU LEARN launch')
    parser.add_argument('--train-batches', type=positive_int, help='Maximum training batches per GPU per epoch')
    parser.add_argument('--val-batches', type=positive_int, help='Maximum validation batches per GPU per epoch')
    parser.add_argument('--epochs', type=positive_int,
                        help='Training epochs (default: 10 for LEARN-L, 15 for other models)')
    parser.add_argument('--views', type=positive_int, default=360,
                        help='Projection views for all models (default: 360)')
    parser.add_argument('--learn-stages', type=positive_int, default=30,
                        help='LEARN unrolled iterations (reference default: 30)')
    parser.add_argument('--learn-projector', choices=('cuda', 'cpu'), default='cuda',
                        help='LEARN ASTRA projector backend (default: cuda)')
    parser.add_argument('--learn-no-checkpoint', action='store_true',
                        help='Disable LEARN activation checkpointing (uses more GPU memory)')
    parser.add_argument('--seed', type=nonnegative_int,
                        help='Fix model initialization and data-loader random seeds for comparisons')
    parser.add_argument('--reload-model', action='store_true', help='Resume training from the saved model')
    parser.add_argument('--linfbp-warmup-epochs', type=nonnegative_int, default=2,
                        help='Combination models: ordinary FBP epochs before direct LInFBP replacement (default: 2)')
    parser.add_argument('--linfbp-ramp-epochs', type=positive_int, default=5,
                        help='Deprecated compatibility option; no gradual interpolation weighting is used')
    parser.add_argument('--linfbp-fast', action='store_true', help='Standalone LInFBP-fast (also enables fast backprojection for RED-L/LEARN-L)')
    interpolation_backend = parser.add_mutually_exclusive_group()
    interpolation_backend.add_argument('--linfbp-cuda', dest='linfbp_cuda', action='store_true',
                        help='Fused CUDA interpolation (default for LInFBP-L/RED-L; opt-in for LEARN-L)')
    interpolation_backend.add_argument('--linfbp-torch', dest='linfbp_cuda', action='store_false',
                        help='Use the original PyTorch interpolation instead of the fused CUDA kernel')
    parser.set_defaults(linfbp_cuda=None)
    parser.add_argument('--linfbp-chunk-pixels', type=positive_int, default=4096)
    parser.add_argument('--linfbp-lr', type=positive_float,
                        help='RED-L only: interpolation learning rate, including resumed runs (default: 5e-6)')
    parser.add_argument('--init-from-dicdnet', help='DICDNet-L: initialize shared weights from a plain DICDNet checkpoint')
    parser.add_argument('--geometry', choices=('fanflat', 'parallel'), default='fanflat',
                        help='Geometry for acquisition and reconstruction (default: fanflat)')
    parser.add_argument('--checkpoint', help='Explicit inference checkpoint')
    parser.add_argument('--fan-preset', choices=('original', 'fan2'), default='original')
    parser.add_argument('--generalization', action='store_true')
    parser.add_argument('--root-path', help='Override the dataset root in Utils/initParameter.py')
    parser.add_argument('--low-dose', '--lowdose', action='store_true',
                        help='Generate input sinograms from low-dose images; keep normal-dose targets')
    parser.add_argument('--target-folder', help='Directory for model checkpoints and training history')
    parser.add_argument('--workers', type=nonnegative_int, help='Override test data-loader workers')
    parser.add_argument('--max-batches', type=positive_int, help='Maximum test batches')
    add_asd_options(parser, positive_int, nonnegative_int)
    add_red_options(parser, positive_int)
    add_mrfbp_options(parser, positive_int, nonnegative_int)
    add_ssr_options(parser, positive_int, nonnegative_int)
    args = parser.parse_args(argv)
    if args.linfbp_fast or args.linfbp_cuda is False or args.init_from_dicdnet:
        parser.error("This release requires CUDA backends")
    if args.linfbp_lr is not None and args.model != 'RED_L':
        parser.error('--linfbp-lr only applies to the LInFBP branch inside RED-L')
    if args.linfbp_lr is None:
        args.linfbp_lr = 5e-6 if args.model == 'RED_L' else 2e-5
    validate_mrfbp_options(parser, args)
    validate_ssr_options(parser, args)
    if args.geometry is None:
        args.geometry = 'fanflat'
    if args.fan_preset != 'original' and args.geometry != 'fanflat':
        parser.error('--fan-preset fan2 requires --geometry fanflat')
    if args.model in ('MRFBP', 'MRFBP_PARALLEL') and args.checkpoint:
        parser.error('MR-FBP fits each sinogram independently and does not use --checkpoint')
    if args.model == 'LInFBP_L_90to360' and args.views != 360:
        parser.error('--linfbp-l-interp acquires 90 views and requires --views 360 for reconstruction')
    if args.linfbp_fast and args.model == 'LInFBP_L':
        args.model = 'LInFBP_fast'
    if args.model == 'LInFBP_fast':
        args.linfbp_fast = True
    if args.linfbp_cuda is None:
        args.linfbp_cuda = args.model in ('LInFBP_L', 'LInFBP_L_90to360', 'RED_L', 'LEARN_L') and not args.linfbp_fast
    if args.linfbp_cuda and args.linfbp_fast:
        parser.error('--linfbp-cuda and --linfbp-fast select different backends; choose one')
    if args.linfbp_cuda and args.model not in ('LEARN_L', 'LInFBP_L', 'LInFBP_L_90to360', 'RED_L'):
        parser.error('--linfbp-cuda supports LEARN-L, LInFBP-L and RED-L')
    if (args.generalization or args.checkpoint) and args.is_train is not False:
        parser.error('--generalization/--checkpoint require --test')
    validate_asd_options(parser, args)
    if args.epochs is None:
        args.epochs = 10 if args.model == 'LEARN_L' else 15
    if not MODELS[args.model][2]:
        if args.is_train is True:
            parser.error('{} is an evaluation-only model and cannot be trained'.format(args.model))
        args.is_train = False
        args.reload_model = False
    elif args.is_train is None:
        args.is_train = True
    if args.init_from_dicdnet:
        if args.model != 'DICDNet_L' or not args.is_train or args.reload_model:
            parser.error('--init-from-dicdnet requires a new DICDNet-L training run, without --test or --reload-model')
    validate_red_options(parser, args, args.model)
    if args.linfbp_fast and args.model not in ('LInFBP_fast', 'LInFBP_L_90to360', 'RED_L', 'LEARN_L'):
        parser.error('--linfbp-fast currently supports LInFBP-L, RED-L and LEARN-L')
    return args


def configure_options(opt, args):
    opt.net_name = args.model
    for phase, limit in [('train', args.train_batches), ('val', args.val_batches)]:
        if limit is not None:
            opt.batch_num[phase] = limit
    if args.workers is not None:
        for phase in ('train', 'val'):
            opt.num_workers[phase] = args.workers
    opt.is_train = args.is_train
    opt.is_shuffle = args.is_train
    opt.low_dose = args.low_dose
    opt.ssr_settings = ssr_settings(args)
    opt.reload_model = MODELS[args.model][2] and (args.reload_model or not args.is_train)
    opt.linfbp_warmup_epochs = args.linfbp_warmup_epochs
    opt.linfbp_ramp_epochs = args.linfbp_ramp_epochs
    opt.linfbp_fast = args.linfbp_fast
    opt.linfbp_cuda = args.linfbp_cuda
    opt.linfbp_chunk_pixels = args.linfbp_chunk_pixels
    opt.linfbp_lr = args.linfbp_lr
    opt.views = args.views
    opt.acquisition_views = 90 if args.model == 'LInFBP_L_90to360' else args.views
    opt.learn_stages = args.learn_stages
    opt.learn_projector = args.learn_projector
    opt.learn_no_checkpoint = args.learn_no_checkpoint
    opt.red_channels = args.red_channels
    opt.red_sino_scale = args.red_sino_scale
    opt.red_image_scale = args.red_image_scale
    opt.red_no_checkpoint = args.red_no_checkpoint
    opt.red_l_only_epochs = args.red_l_only_epochs
    opt.red_l_direct = args.red_l_direct
    opt.red_l_fixed = args.red_l_fixed
    for key in ('mrfbp_backend', 'mrfbp_gpu_index', 'mrfbp_debug', 'mrfbp_output_support', 'mrfbp_linear_bins', 'mrfbp_rcond', 'mrfbp_fan_extension', 'mrfbp_fan_model',
                'mrfbp_reg_grad', 'mrfbp_reg_wav', 'mrfbp_wav_bas'):
        setattr(opt, key, getattr(args, key))
    if args.model in ('RED', 'RED_L') and args.workers is not None:
        for phase in ('train', 'val', 'test'):
            opt.num_workers[phase] = args.workers
    if args.model in ('RED', 'RED_L') and args.max_batches is not None:
        for phase in ('train', 'val', 'test'):
            opt.batch_num[phase] = args.max_batches
    opt.asd_settings = asd_settings(args)
    opt.asd_backend = args.asd_backend
    opt.asd_gpu_index = args.asd_gpu_index
    if args.workers is not None or args.model in ('ASDPOCS', 'MRFBP', 'MRFBP_PARALLEL', 'SSR'):
        opt.num_workers['test'] = args.workers if args.workers is not None else 0
    if args.max_batches is not None:
        opt.batch_num['test'] = args.max_batches
    if args.model in ('ASDPOCS', 'MRFBP', 'MRFBP_PARALLEL', 'SSR'):
        opt.use_cuda = False  # adapter selects its own device; evaluator receives CPU data
    if args.root_path is not None:
        opt.root_path = args.root_path
    if args.target_folder is not None:
        opt.target_folder = args.target_folder
    elif args.model == 'LInFBP_L_90to360':
        opt.target_folder = os.path.join(getattr(opt, 'target_folder', 'Results'),
                                         '90to360view', 'linfbp_l_linear_switch')
    elif args.views != 100:
        opt.target_folder = os.path.join(getattr(opt, 'target_folder', 'Results'), '{}view'.format(args.views))
    if args.target_folder is None and args.model in ('LEARN', 'LEARN_L'):
        if args.model == 'LEARN_L':
            opt.target_folder = os.path.join(getattr(opt, 'target_folder', 'Results'),
                                            'learn_l_' + args.learn_projector)
        elif args.learn_projector == 'cuda':
            opt.target_folder = os.path.join(getattr(opt, 'target_folder', 'Results'), 'learn_cuda')
    if args.target_folder is None and args.model == 'ASDPOCS':
        opt.target_folder = os.path.join(opt.target_folder, 'asd_pocs_' + args.asd_backend)
    if args.target_folder is None and args.model == 'MRFBP':
        opt.target_folder = os.path.join(opt.target_folder, 'mrfbp_{}_{}'.format(args.geometry, args.mrfbp_backend))
        opt.target_folder += '_official'
        if args.mrfbp_output_support == 'circle':
            opt.target_folder += '_circle'
        elif args.geometry == 'fanflat':
            opt.target_folder += '_rectangle'
    if args.target_folder is None and args.model == 'MRFBP_PARALLEL':
        opt.target_folder = os.path.join(opt.target_folder, 'mrfbp_parallel_paper')
    if args.target_folder is None and args.model == 'SSR':
        opt.target_folder = os.path.join(opt.target_folder, ssr_folder(args))
    if args.target_folder is None and args.model in ('RED', 'RED_L'):
        opt.target_folder = os.path.join(opt.target_folder, args.model.lower() + ('_direct' if args.red_l_direct else ''))
    if args.target_folder is None and args.model == 'LInFBP_fast':
        opt.target_folder = os.path.join(opt.target_folder, 'linfbp_fast')
    if args.target_folder is None and args.model in ('LInFBP_L', 'LInFBP_fast', 'DICDNet_L', 'LEARN_L', 'RED_L'):
        if args.model in ('LInFBP_L', 'DICDNet_L'):
            opt.target_folder = os.path.join(opt.target_folder, args.model.lower())
        opt.target_folder += '_switch'
    if args.low_dose and args.target_folder is None:
        opt.target_folder += '_lowdose'
    return opt


def build_model(name, geo, opt):
    if name == 'RED_L' and getattr(opt, 'red_l_fixed', False):
        from Model.RED_L import RED_L_Fixed
        return RED_L_Fixed(geo, opt)
    if name == 'RED_L' and getattr(opt, 'red_l_direct', False):
        from Model.RED_L import RED_L_Direct
        return RED_L_Direct(geo, opt)
    module, class_name, _ = MODELS[name]
    return getattr(import_module(module), class_name)(geo, opt)


