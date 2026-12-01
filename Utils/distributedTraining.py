"""Two-process LEARN training, retaining ordinary single-GPU checkpoints."""
import os
from contextlib import contextmanager


@contextmanager
def cache_lock(path):
    # Geometry caches can otherwise be written by both ranks on the first run.
    import fcntl
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path + '.lock', 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def initialize(args):
    if int(os.environ.get('WORLD_SIZE', '1')) == 1:
        return False
    if args.model != 'LEARN' or not args.is_train:
        raise ValueError('Distributed training currently supports --learn training only')
    import torch
    import torch.distributed as dist
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    dist.init_process_group(backend='nccl', init_method='env://')
    print('DDP rank {}/{} | GPU {} | per-GPU batch=1 | global batch={}'.format(
        dist.get_rank(), dist.get_world_size(), local_rank, dist.get_world_size()), flush=True)
    return True


def make_loaders(datasets, opt, seed):
    import torch.distributed as dist
    from torch.utils.data import DataLoader, DistributedSampler, Sampler

    class ValidationSampler(Sampler):
        # No padded duplicate validation samples; validation bypasses DDP forward.
        def __iter__(self):
            return iter(range(dist.get_rank(), len(datasets['val']), dist.get_world_size()))

        def __len__(self):
            return len(range(dist.get_rank(), len(datasets['val']), dist.get_world_size()))

    samplers = dict(train=DistributedSampler(datasets['train'], shuffle=True,
                                             seed=seed if seed is not None else 0),
                    val=ValidationSampler(datasets['val']))
    return {phase: DataLoader(datasets[phase], batch_size=1, sampler=samplers[phase],
                              num_workers=opt.num_workers[phase], pin_memory=True)
            for phase in ('train', 'val')}


def launch_or_run(main, parse_args):
    import sys
    import subprocess
    import torch
    args = parse_args()
    external = int(os.environ.get('WORLD_SIZE', '1')) > 1
    if args.model == 'LEARN' and args.is_train and not args.single_gpu and not external:
        if torch.cuda.device_count() >= 2:
            env = dict(os.environ)
            for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
                env[key] = '4'
            argv = sys.argv[1:]
            if '--workers' not in argv:
                argv += ['--workers', '4']
            print('Launching LEARN on two GPUs (global batch=2).', flush=True)
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                       '--nnodes=1', '--nproc_per_node=2', os.path.abspath(sys.argv[0])] + argv
            raise SystemExit(subprocess.call(command, env=env))
    if not external:
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
