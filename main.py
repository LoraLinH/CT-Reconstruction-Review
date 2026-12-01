import os
import pickle
from Utils.modelSelection import parse_args, configure_options, build_model



def main(argv=None, sparse_config=None):
    args = parse_args(argv)
    from Utils.distributedTraining import initialize
    distributed = initialize(args)
    if args.linfbp_cuda:
        from Model.linfbp_cuda import load_extension
        load_extension()
        print('LInFBP backend: fused CUDA (forward + backward)')
    import numpy as np
    import torch
    import random
    from scipy.fftpack import fft, fftshift
    from torch.utils.data import DataLoader
    import torch.nn as nn
    from torch.optim import lr_scheduler
    from Utils.initParameter import InitPara
    from Datasets.imageProcess import Transpose, TensorFlip, MayoTrans, SinoTrans
    from Datasets.datasets import TrainDataSet
    from Solver.train import train_model
    from Solver.test import test_model

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = args.seed is None
    torch.backends.cudnn.deterministic = args.seed is not None
    loader_generators = {}
    for index, phase in enumerate(['train', 'val', 'test']):
        generator = None
        if args.seed is not None:
            generator = torch.Generator().manual_seed(args.seed + index)
        loader_generators[phase] = generator
    opt = configure_options(InitPara(), args)
    opt.distributed = distributed
    opt.save_reconstructions = False
    print('Model: {} | Mode: {} | Views: {}'.format(opt.net_name, 'train' if opt.is_train else 'test', opt.views))
    if opt.net_name in ('LInFBP_L', 'LInFBP_L_90to360', 'LInFBP_fast', 'RED_L', 'LEARN_L') and not opt.linfbp_cuda:
        print('LInFBP backend: {}'.format('chunked PyTorch' if opt.linfbp_fast else 'original PyTorch'))
    if not opt.use_cuda and opt.net_name not in ('ASDPOCS', 'MRFBP', 'MRFBP_PARALLEL', 'SSR'):
        raise RuntimeError('The current backprojection models require a CUDA-enabled PyTorch installation.')
    if opt.is_train:
        for folder in ['Model_save', 'Loss_save', 'Optimizer_save']:
            os.makedirs(os.path.join(opt.target_folder, folder), exist_ok=True)

    geo = {'nVoxelX': 512, 'sVoxelX': 340.0192, 'dVoxelX': 0.6641,
                'nVoxelY': 512, 'sVoxelY': 340.0192, 'dVoxelY': 0.6641,
                'nDetecU': 736, 'sDetecU': 0.6848*2*736, 'dDetecU': 0.6848*2,
                'offOriginX': 0.0, 'offOriginY': 0.0,
                'views': opt.views, 'slices': 1,
                'DSD': 1085.6, 'DSO': 595.0, 'DOD': 490.6,
                'start_angle': 0.0, 'end_angle': 2*np.pi,
                'mode': args.geometry, 'extent': 1, # currently extent supports 1, 2, or 3.
                }

    from Utils.fanGeometry import apply_fan_preset, geometry_parameters, fan_cache_path
    geo = apply_fan_preset(geo, args.fan_preset)
    opt.geometry_parameters = geometry_parameters(geo)
    opt.fan_preset = args.fan_preset
    if args.geometry == 'fanflat':
        print('Geometry: fanflat | Preset: {} | DSO={} mm | DSD={} mm | DOD={} mm | detector pitch={} mm'.format(
            args.fan_preset, geo['DSO'], geo['DSD'], geo['DOD'], geo['dDetecU']))

    if args.geometry == 'parallel':
        geo['end_angle'] = np.pi
        geo['dDetecU'] *= geo['DSO'] / geo['DSD']
        geo['sDetecU'] = geo['dDetecU'] * geo['nDetecU']
        print('Geometry: parallel | Angles: [0, pi) | detector pitch={} mm'.format(geo['dDetecU']))

    # Acquisition and reconstruction grids are independent for sparse-view SI.
    opt.geometry_parameters = geometry_parameters(geo)
    acquisition_geo = dict(geo)
    acquisition_geo['views'] = opt.acquisition_views
    if opt.net_name == 'LInFBP_L_90to360':
        if sparse_config is not None:
            raise ValueError('Use main_linfbp_interp90.py for the standalone 90-to-360 training protocol')
        print('Acquisition: 90 views | Periodic linear angular interpolation: 90 -> 360 | FBP indices: 360 views')
    if sparse_config is not None:
        acquisition_geo['views'] = sparse_config['input_views']
        opt.num_workers['test'] = sparse_config['workers']
        opt.batch_num['test'] = sparse_config['max_batches']
        print('Sparse acquisition: {} views | Reconstruction: {} views | Method: {}'.format(
            acquisition_geo['views'], geo['views'], sparse_config['method']))



    pre_trans_img = [Transpose(), TensorFlip(0), TensorFlip(1)]
    post_trans_img = MayoTrans(opt.WaterAtValue, trans_style='image')
    post_trans_sino = SinoTrans(trans_style='sino')

    print('Constructing Datasets...')
    print('Sinogram source: {} | Target: normal-dose image'.format(
        'low-dose image' if opt.low_dose else 'normal-dose image'))
    if opt.is_train:
        datasets = {'train': TrainDataSet(opt.root_path, opt.TrainFolder, acquisition_geo, None if opt.Dataset_name == 'MayoRaw' else pre_trans_img, post_trans_img, post_trans_sino, opt.Dataset_name, low_dose=opt.low_dose),
                    'val': TrainDataSet(opt.root_path, opt.ValFolder, acquisition_geo, None if opt.Dataset_name == 'MayoRaw' else pre_trans_img, post_trans_img, post_trans_sino, opt.Dataset_name, low_dose=opt.low_dose)}
        
        if distributed:
            from Utils.distributedTraining import make_loaders
            dataloaders = make_loaders(datasets, opt, args.seed)
        else:
            dataloaders = {x: DataLoader(datasets[x], opt.batch_size[x], shuffle=True if x =='train' else False, pin_memory=True, num_workers=opt.num_workers[x], generator=loader_generators[x]) for x in ['train', 'val']}
        dataset_sizes = {x: opt.batch_num[x]*opt.batch_size[x] for x in ['train', 'val']}
    else:
        datasets = {'test': TrainDataSet(opt.root_path, opt.TestFolder, acquisition_geo, None, post_trans_img, post_trans_sino, 'Mayo_test' if opt.Dataset_name == 'Mayo' else 'MayoRaw_test', low_dose=opt.low_dose)}
        dataloaders = {x: DataLoader(datasets[x], opt.batch_size[x], shuffle=opt.is_shuffle, pin_memory=True, num_workers=opt.num_workers[x], generator=loader_generators[x]) for x in ['test']}
        dataset_sizes = {x: opt.batch_num[x]*opt.batch_size[x] for x in ['test']}
    for phase, dataset in datasets.items():
        if len(dataset) == 0:
            raise ValueError('No {} images found under {}. Check --root-path and dataset folders.'.format(phase, opt.root_path))
    print('Done!')

    if opt.net_name == 'ASDPOCS':
        return evaluate_asd_pocs(dataloaders, geo, opt, args.seed)
    if opt.net_name == 'MRFBP':
        return evaluate_mrfbp(dataloaders, geo, opt, args.seed)
    if opt.net_name == 'MRFBP_PARALLEL':
        return evaluate_mrfbp_parallel(dataloaders, geo, opt, args.seed)
    if opt.net_name == 'SSR':
        return evaluate_ssr(dataloaders, geo, opt, args.seed)

    w = (geo['nDetecU'] - 1) / 2
    s = geo['dDetecU'] * (np.arange(geo['nDetecU']) - w)
    gam = np.arctan(s / geo['DSD'])
    w1 = np.abs(geo['DSO'] * np.cos(gam) - 0 * np.sin(gam)) / geo['DSD']
    if args.geometry == 'parallel':
        w1 = np.ones_like(w1)
    geo['w1'] = torch.from_numpy(w1).cuda()

    npad = 2 ** np.ceil(np.log2(2 * geo['nDetecU'] - 1))  # padded size
    npad = int(npad)
    nnp = np.arange(-(npad // 2), npad // 2)
    h = np.zeros_like(nnp, dtype=float)
    h[npad // 2] = 1 / 4
    odd = nnp % 2 == 1
    h[odd] = -1 / (np.pi * nnp[odd]) ** 2
    h /= geo['dDetecU'] ** 2
    Hk = np.real(fft(fftshift(h)))

    window = np.ones((npad))
    # window = hann(npad)
    window = fftshift(window)
    Hk = Hk * window
    geo['filter'] = torch.from_numpy(Hk * geo['dDetecU']).cuda()

    betas = np.linspace(geo['start_angle'], geo['end_angle'], geo['views'], False)
    betas = np.expand_dims(np.expand_dims(betas, 0), 0)
    xc = np.arange(1, geo['nVoxelX'] + 1) - (geo['nVoxelX'] + 1) / 2
    yc = np.arange(1, geo['nVoxelY'] + 1) - (geo['nVoxelY'] + 1) / 2
    yc = np.flip(yc)
    xc = np.expand_dims(np.expand_dims(xc, -1), 0) * geo['dVoxelX']
    yc = np.expand_dims(np.expand_dims(yc, -1), -1) * geo['dVoxelY']
    d_loop = geo['DSO'] - xc * np.sin(betas) + yc * np.cos(betas)  # dso - y_beta
    mag = geo['DSD'] / d_loop
    geo['w2'] = torch.from_numpy(mag ** 2).cuda()  # [np] image-domain weighting

    if args.geometry == 'parallel':
        geo['w2'] = torch.ones_like(geo['w2'])

    indices_path = 'Results/test_512_{}_fan.dat'.format(geo['views'])
    downloaded_indices_path = 'Results/indices_{}view.dat'.format(geo['views'])
    if args.fan_preset == 'fan2':
        indices_path = fan_cache_path(geo)
        downloaded_indices_path = indices_path
    if args.geometry == 'parallel':
        indices_path = 'Results/parallel_v1_512_{}.dat'.format(geo['views'])
        downloaded_indices_path = indices_path
    from Utils.distributedTraining import cache_lock
    with cache_lock(indices_path):
        if not os.path.isfile(indices_path) and os.path.isfile(downloaded_indices_path):
            indices_path = downloaded_indices_path
        if os.path.isfile(indices_path):
            print('Loading sinoIndices...')
            geo['indices'] = pickle.load(open(indices_path, "rb"))
            print('Done!')
        else:
            print('Generating sinoIndices on CPU (NumPy; no PyCUDA required)...')
            from Solver.pixelIndexCal_cuda import PixelIndexCal_cuda
            geo['indices'], _ = PixelIndexCal_cuda(geo)
            del _
            os.makedirs(os.path.dirname(indices_path), exist_ok=True)
            f = open(indices_path, "wb")
            pickle.dump(geo['indices'], f, True)
            f.close()
            print('Done!')

    expected_indices = geo['nVoxelX'] * geo['nVoxelY'] * geo['views'] * geo['extent']
    if geo['indices'].numel() != expected_indices:
        raise ValueError('Cached indices in {} do not match the {}-view geometry'.format(indices_path, geo['views']))
    if opt.use_cuda:
        geo['indices'] = geo['indices'].cuda()
        print('CUDA!')

    net = build_model(opt.net_name, geo, opt)
    if opt.net_name == 'RED_L':
        print('RED-L: {} epochs RED-only/linear FBP, then {} epochs L-only/RED frozen, then end-to-end.'.format(
            args.linfbp_warmup_epochs, args.red_l_only_epochs))
    if args.init_from_red:
        from Utils.redCheckpoint import prepare_red_checkpoint
        if not os.path.isfile(args.init_from_red):
            raise FileNotFoundError('RED checkpoint not found: {}'.format(args.init_from_red))
        checkpoint = torch.load(args.init_from_red, map_location='cpu')
        state, image_only, has_geometry = prepare_red_checkpoint(
            checkpoint, net.state_dict(), direct=args.red_l_direct)
        net.load_state_dict(state, strict=True)
        del checkpoint, state
        print('Fine-tuning weights from {}; using a new optimizer and validation history.'.format(args.init_from_red))
        if image_only:
            print('Image-only checkpoint: the new sinogram RED starts as identity and will also train.')
        if not has_geometry:
            print('Legacy checkpoint has no geometry metadata; ensure its acquisition matches --views and current geometry.')
    if opt.net_name in ('LEARN', 'LEARN_L'):
        backend_label = 'CUDA FP_CUDA/BP_CUDA' if opt.learn_projector == 'cuda' else 'CPU line_fanflat/BP'
        print('{}: {} stages; ASTRA {}; activation checkpointing {}'.format(
            opt.net_name, opt.learn_stages, backend_label, 'off' if opt.learn_no_checkpoint else 'on'))
        print('LEARN results: {}'.format(opt.target_folder))
    if args.init_from_dicdnet:
        if not os.path.isfile(args.init_from_dicdnet):
            raise FileNotFoundError('DICDNet initialization checkpoint not found: {}'.format(args.init_from_dicdnet))
        checkpoint = torch.load(args.init_from_dicdnet, map_location='cpu')
        net.initialize_from_dicdnet(checkpoint)
        del checkpoint
        print('Initialized DICDNet-L shared weights from {}'.format(args.init_from_dicdnet))
    criterion = nn.MSELoss()

    if not opt.reload_model:
        min_loss = None
        pre_losses = None
    else:
        # epoch_reload_path = opt.target_folder + 'Model_save/{}.pkl'.format(model_name)
        epoch_reload_path = os.path.join(opt.target_folder, 'Model_save', 'best_val_model_{}.pkl'.format(opt.net_name))
        epoch_reload_path = args.checkpoint or epoch_reload_path
        if os.path.isfile(epoch_reload_path):
            print('Loading previously trained network: {}...'.format(epoch_reload_path))
            checkpoint = torch.load(epoch_reload_path, map_location = lambda storage, loc: storage)
            # model_dict = net.state_dict()
            # checkpoint = {k: v for k, v in checkpoint.items() if k in model_dict}
            # model_dict.update(checkpoint)
            model_dict = checkpoint
            if args.generalization:
                from Utils.generalization import transfer_state
                model_dict = transfer_state(checkpoint, net.state_dict())
            net.load_state_dict(model_dict)
            del checkpoint
            torch.cuda.empty_cache()
            print('Done!')

        else:
            raise FileNotFoundError('Model checkpoint not found: {}'.format(epoch_reload_path))

        min_loss_path = os.path.join(opt.target_folder, 'Loss_save', 'min_loss_{}.dat'.format(opt.net_name)) if opt.is_train else ''
        min_loss = pickle.load(open(min_loss_path, "rb")) if os.path.isfile(min_loss_path) else None
        pre_losses_path = os.path.join(opt.target_folder, 'Loss_save', 'losses_{}.dat'.format(opt.net_name)) if opt.is_train else ''
        pre_losses = pickle.load(open(pre_losses_path, "rb")) if os.path.isfile(pre_losses_path) else None

    if opt.use_cuda:
        net.cuda()
        criterion.cuda()

    if sparse_config is not None and sparse_config['method'] not in ('fbp', 'asd-pocs', 'red', 'red-l'):
        from Model.sparse_fbp import SinogramInterpolationFBP
        net = SinogramInterpolationFBP(net, sparse_config['input_views'],
                                      geo['views'], sparse_config['method'],
                                      sparse_config.get('alpha', 0.5)).cuda()

    if not opt.is_train:
        net.eval()
        try:
            metrics = test_model(dataloaders, net, criterion, opt)
            from Utils.generalization import save_report
            save_report(metrics, args, opt, geo, sparse_config)
            return metrics
        finally:
            if opt.net_name in ('LEARN', 'LEARN_L'):
                (net.module if hasattr(net, 'module') else net).projector.close()

    from Utils.trainingOptimizer import build_optimizer, restore_optimizer, print_learning_rates
    optimizer_ft = build_optimizer(net, opt.net_name, args.linfbp_lr)

    if opt.is_train and opt.reload_model:
        optimizer_name = "backup_optimizer_{}".format(opt.net_name)
        optimizer_reload_path = os.path.join(opt.target_folder, 'Optimizer_save', '{}.pkl'.format(optimizer_name))
        if os.path.isfile(optimizer_reload_path):
            print('Loading previous optimizer: {}...'.format(optimizer_name))
            checkpoint = torch.load(optimizer_reload_path, map_location = lambda storage, loc: storage)
            restore_optimizer(optimizer_ft, checkpoint, net, args.linfbp_lr)
            del checkpoint
            torch.cuda.empty_cache()
            print('Done!')

    if distributed:
        from torch.nn.parallel import DistributedDataParallel
        net = DistributedDataParallel(net, device_ids=[torch.cuda.current_device()],
                                      broadcast_buffers=False)
        # LEARN reuses its FBP in reentrant activation checkpoints.
        net._set_static_graph()
    print_learning_rates(optimizer_ft)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=1000, gamma=0.5) if opt.is_lr_scheduler else None


    try:
        return train_model(dataloaders, net, optimizer_ft, criterion, exp_lr_scheduler, min_loss, pre_losses, num_epochs=args.epochs, dataset_sizes=dataset_sizes, opt=opt)
    finally:
        if opt.net_name in ('LEARN', 'LEARN_L'):
            (net.module if hasattr(net, 'module') else net).projector.close()


def evaluate_ssr(dataloaders, geo, opt, seed):
    import json
    from Solver.test import test_model
    net = build_model('SSR', geo, opt)
    print('SSR 2006 PL/quadratic SPS | input={} | {} | ordinary ASTRA FBP'.format(
        opt.ssr_settings['input'], geo['mode']))
    try:
        metrics = test_model(dataloaders, net, None, opt)
        report = dict(model='SSR', implementation='ssr2006_pl_quadratic_sps',
                      target_paper_doi='10.1109/TMI.2006.875429',
                      verified_equation_source_doi='10.1155/IJBI/2006/41380',
                      scope='PL line-integral branch with quadratic penalty; not all paper variants',
                      geometry=geo['mode'], views=geo['views'], settings=opt.ssr_settings,
                      acquisition='direct projection of low-dose image' if opt.low_dose
                      else 'direct projection of normal-dose image',
                      statistical_input='deterministic pseudo-count adaptation', additional_noise=False,
                      metrics=metrics, sample_count=net.sample_index, seed=seed,
                      angular_completion=False, reconstruction='ordinary ASTRA Ram-Lak FBP',
                      baseline='FBP from the original input projection; metrics.input_fbp',
                      geometry_parameters=opt.geometry_parameters, root_path=opt.root_path,
                      test_folders=opt.TestFolder, low_dose=opt.low_dose)
        path = os.path.join(opt.target_folder, 'metrics.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
        print('Saved SSR settings, metrics and same-measurement baseline: '+path)
        return metrics
    finally:
        net.projector.close()


def evaluate_mrfbp_parallel(dataloaders, geo, opt, seed):
    import json
    from Solver.test import test_model
    net = build_model('MRFBP_PARALLEL', geo, opt)
    print('Independent parallel MR-FBP | spatial exponential bins | FP_CUDA/BP_CUDA | float64 SVD')
    try:
        metrics = test_model(dataloaders, net, None, opt)
        report = dict(model='MRFBP_PARALLEL', implementation='parallel_paper_equations_v1',
                      paper_doi='10.1109/TIP.2014.2341971', geometry='parallel', views=geo['views'],
                      metrics=metrics, sample_count=net.sample_index, backend='cuda',
                      gpu_index=opt.mrfbp_gpu_index, linear_bins=opt.mrfbp_linear_bins,
                      rcond=opt.mrfbp_rcond, output_support='rectangle', regularization=None,
                      filter_fit_uses_reference=False, angular_completion=False,
                      geometry_parameters=opt.geometry_parameters, root_path=opt.root_path,
                      test_folders=opt.TestFolder, low_dose=opt.low_dose, seed=seed)
        with open(os.path.join(opt.target_folder, 'metrics.json'), 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
        return metrics
    finally:
        net.projector.close()


def evaluate_mrfbp(dataloaders, geo, opt, seed):
    """Use ASTRA BP/FP directly; no learned network, PyTorch BP indices, or labels in filter fitting."""
    import json
    from Solver.test import test_model
    net = build_model('MRFBP', geo, opt)
    rectangular = geo['mode'] == 'fanflat' and opt.mrfbp_output_support == 'full'
    variant = 'MR-FBP v1.0{} ({}, output support={})'.format(
        ' with rectangular fitting' if rectangular else '', geo['mode'], opt.mrfbp_output_support)
    print('{} | ASTRA {} FP/BP | Per-sinogram filter fit, no training'.format(variant, opt.mrfbp_backend))
    try:
        metrics = test_model(dataloaders, net, None, opt)
        report = dict(model='MRFBP', variant=variant, geometry=geo['mode'], views=geo['views'],
                      metrics=metrics, backend=opt.mrfbp_backend, gpu_index=opt.mrfbp_gpu_index,
                      linear_bins=opt.mrfbp_linear_bins, rcond=opt.mrfbp_rcond,
                      output_support=opt.mrfbp_output_support,
                      author_output_modified=opt.mrfbp_output_support != 'full',
                      author_algorithm_modified=rectangular,
                      matrix_support='rectangle' if rectangular else 'circle',
                      matrix_columns_circle_masked=not rectangular,
                      final_image_masked=opt.mrfbp_output_support == 'circle',
                      angular_completion=False, sample_count=net.sample_index,
                      filter_fit_uses_reference=False, paper_doi='10.1109/TIP.2014.2341971',
                      reconstruction_family=net.projector.reconstruction_family,
                      fan_model='official_v1_0' if geo['mode'] == 'fanflat' else None,
                      implementation='v1_0_fan_rectangle' if rectangular else 'official_v1_0',
                      source_tag=net.projector.reference.metadata['tag'],
                      source_commit=net.projector.reference.metadata['commit'],
                      source_checksums=net.projector.reference.metadata['files'],
                      reg_grad=opt.mrfbp_reg_grad, reg_wav=opt.mrfbp_reg_wav,
                      physical_length_per_reference_pixel=net.projector.length_unit,
                      geometry_parameters=opt.geometry_parameters, fan_preset=opt.fan_preset,
                      root_path=opt.root_path, test_folders=opt.TestFolder, low_dose=opt.low_dose,
                      acquisition='projection of reconstructed low-dose image' if opt.low_dose
                      else 'noiseless projection of full-dose reference', seed=seed)
        with open(os.path.join(opt.target_folder, 'metrics.json'), 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
        return metrics
    finally:
        net.projector.close()


def evaluate_asd_pocs(dataloaders, geo, opt, seed):
    """Run MBIR on the selected backend without allocating FBP weights or indices."""
    import json
    from Solver.test import test_model
    net = build_model(opt.net_name, geo, opt)
    backend_label = 'GPU SART_CUDA + GPU TV' if opt.asd_backend == 'cuda' else 'CPU ART + CPU TV'
    print('ASD-POCS: {}, zero initialization, {} outer iterations, '
          '{} TV steps; epsilon = {} * ||y||_2'.format(
              backend_label, opt.asd_settings['iterations'], opt.asd_settings['tv_steps'],
              opt.asd_settings['epsilon_rel']))
    try:
        metrics = test_model(dataloaders, net, None, opt)
        path = os.path.join(opt.target_folder, 'metrics.json')
        report = dict(model='ASDPOCS', geometry=geo['mode'], views=geo['views'],
                      reconstruction_views=geo['views'], metrics=metrics,
                      settings=opt.asd_settings, backend=backend_label,
                      variant='SART-based ASD-POCS' if opt.asd_backend == 'cuda' else 'ART ASD-POCS',
                      gpu_index=opt.asd_gpu_index if opt.asd_backend == 'cuda' else None,
                      initialization='zero', output_stage='after POCS',
                      stop_counts=net.status_counts, seed=seed,
                      geometry_parameters=opt.geometry_parameters, fan_preset=opt.fan_preset,
                      root_path=opt.root_path, test_folders=opt.TestFolder,
                      low_dose=opt.low_dose,
                      acquisition='projection of reconstructed low-dose image' if opt.low_dose
                      else 'noiseless projection of full-dose reference',
                      workers=opt.num_workers['test'], max_batches=opt.batch_num['test'])
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
        print('Saved ASD-POCS metrics: {} | Stops: {}'.format(path, net.status_counts))
        return metrics
    finally:
        net.projector.close()


if __name__ == '__main__':
    from Utils.distributedTraining import launch_or_run
    launch_or_run(main, parse_args)

