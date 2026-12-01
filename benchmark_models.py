"""Run all reconstruction speed/parameter benchmarks without training or datasets."""
import argparse
import csv
import gc
import json
import time
from pathlib import Path

from Utils.modelSelection import MODELS, model_name, positive_int, parse_args, configure_options, build_model


def make_geometry(args, opt):
    import numpy as np
    import torch
    from scipy.fftpack import fft, fftshift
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

    if opt.net_name in ('SSR', 'MRFBP', 'ASDPOCS'):
        return geo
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

    from Solver.pixelIndexCal_cuda import PixelIndexCal_cuda
    geo['indices'], unused = PixelIndexCal_cuda(geo)
    del unused
    geo['indices'] = geo['indices'].cuda()
    return geo


def run_model(name, settings):
    import numpy as np
    import torch
    from Utils.initParameter import InitPara
    from Solver.astraProjection import AstraProjection
    from Solver.reconstruction import reconstruct
    args = parse_args(['--model', name, '--test', '--single-gpu',
                       '--views', str(settings.views), '--target-folder',
                       str(settings.output / name)])
    opt = configure_options(InitPara(), args)
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    geo = make_geometry(args, opt)
    # A smooth nonempty phantom gives iterative solvers a meaningful input.
    y, x = np.mgrid[-1:1:complex(geo['nVoxelY']), -1:1:complex(geo['nVoxelX'])]
    phantom = (0.02 * ((x / 0.7)**2 + (y / 0.85)**2 < 1)
               + 0.006 * ((x + 0.2)**2 + (y - 0.1)**2 < 0.12**2)).astype(np.float32)
    projector = AstraProjection(geo, backend='cuda')
    try:
        sino = projector.forward_numpy(phantom)
    finally:
        projector.close()
    inputs = torch.from_numpy(np.asarray(sino, dtype=np.float32))[None, None]
    model = None
    try:
        model = build_model(name, geo, opt)
        if opt.use_cuda:
            model = model.cuda()
            inputs = inputs.cuda()
        # Benchmark the final architecture, including learned interpolation.
        if callable(getattr(model, 'set_training_epoch', None)):
            model.set_training_epoch(args.linfbp_warmup_epochs + args.red_l_only_epochs + 1)
        model.eval()
        for _ in range(settings.warmup):
            reconstruct(model, inputs)
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(settings.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = reconstruct(model, inputs)
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - start)
            if not torch.isfinite(output).all().item():
                raise RuntimeError('Reconstruction produced non-finite values')
        parameters = list(model.parameters())
        mean_ms = float(np.mean(elapsed) * 1000)
        return dict(model=name, status='ok', geometry=args.geometry, views=settings.views,
                    mean_ms=mean_ms, median_ms=float(np.median(elapsed)*1000),
                    images_per_second=1000 / mean_ms,
                    parameters=sum(p.numel() for p in parameters),
                    parameter_mib=sum(p.numel()*p.element_size() for p in parameters)/2**20,
                    buffer_mib=sum(b.numel()*b.element_size() for b in model.buffers())/2**20,
                    error='')
    finally:
        if model is not None:
            resource = getattr(model, 'projector', None)
            if callable(getattr(resource, 'close', None)):
                resource.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', type=model_name, default=list(MODELS))
    parser.add_argument('--views', type=positive_int, default=360)
    parser.add_argument('--warmup', type=positive_int, default=1)
    parser.add_argument('--repeats', type=positive_int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('Results/benchmark'))
    settings = parser.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        parser.error('A CUDA-enabled PyTorch environment and GPU are required')
    settings.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in settings.models:
        print('\nBenchmarking {} ...'.format(name), flush=True)
        try:
            row = run_model(name, settings)
        except Exception as exc:
            row = dict(model=name, status='failed', error='{}: {}'.format(type(exc).__name__, exc))
            print(row['error'], flush=True)
        rows.append(row)
        gc.collect()
        torch.cuda.empty_cache()
        report = dict(device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                      views=settings.views, warmup=settings.warmup, repeats=settings.repeats,
                      input='synthetic phantom', weights='random initialization', batch_size=1,
                      results=rows)
        (settings.output / 'benchmark.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    fields = ['model', 'status', 'geometry', 'views', 'mean_ms', 'median_ms',
              'images_per_second', 'parameters', 'parameter_mib', 'buffer_mib', 'error']
    with (settings.output / 'benchmark.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('\nModel           Mean(ms)   Median(ms)    Images/s      Parameters   Size(MiB)')
    for row in rows:
        if row['status'] == 'ok':
            print('{model:14} {mean_ms:10.3f} {median_ms:12.3f} {images_per_second:11.3f} {parameters:15,d} {parameter_mib:11.4f}'.format(**row))
        else:
            print('{}: FAILED - {}'.format(row['model'], row['error']))
    print('\nSaved results to {}'.format(settings.output.resolve()))
    return int(any(row['status'] != 'ok' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())

