import os
import pickle
import time

import torch
from tqdm import tqdm
from Datasets.utils import calc_psnr
from Solver.reconstruction import reconstruct


def tvloss(x, y):
    h_tv = x[..., 1:, :] - x[..., :-1, :]
    h_tv_y = y[..., 1:, :] - y[..., :-1, :]
    w_tv = x[..., 1:] - x[..., :-1]
    w_tv_y = y[..., 1:] - y[..., :-1]
    return torch.mean(torch.abs(h_tv - h_tv_y)) + torch.mean(torch.abs(w_tv - w_tv_y))


def train_model(dataloaders, model, optimizer, criterion=None, scheduler=None,
                min_loss=None, pre_losses=None, num_epochs=25, dataset_sizes=None, opt=None):
    since = time.time()
    distributed = getattr(opt, 'distributed', False)
    core = model.module if distributed else model
    rank = torch.distributed.get_rank() if distributed else 0
    primary = rank == 0
    if not primary:
        print = lambda *args, **kwargs: None
    else:
        from builtins import print
    min_loss = dict(min_loss) if min_loss is not None else {}
    for phase in ['train', 'val']:
        min_loss.setdefault(phase, float('inf'))
    history = pre_losses if isinstance(pre_losses, dict) else {}
    for key in ['train', 'val', 'val_psnr']:
        history[key] = list(history.get(key, []))
    for folder in ['Model_save', 'Loss_save', 'Optimizer_save']:
        os.makedirs(os.path.join(opt.target_folder, folder), exist_ok=True)

    progressive = callable(getattr(type(core), 'set_training_epoch', None))
    first_epoch = core.get_training_epoch() if progressive else 0
    if progressive:
        history['linfbp_scale'] = list(history.get('linfbp_scale', []))
        # Reloading restores the best checkpoint's epoch, not necessarily the
        # last epoch recorded in the previous run's history file.
        for key in ['train', 'val', 'val_psnr', 'linfbp_scale']:
            history[key] = history[key][:first_epoch]
    for epoch in range(first_epoch, first_epoch + num_epochs):
        print('Epoch {}/{}'.format(epoch + 1, first_epoch + num_epochs))
        if progressive:
            scale = core.set_training_epoch(epoch)
            history['linfbp_scale'].append(scale)
            print('Backprojection: {}'.format('LInFBP (direct replacement)' if scale else 'ordinary FBP'))
            if callable(getattr(type(core), 'get_training_stage', None)):
                print('Training stage: {}'.format(core.get_training_stage()))
        if distributed:
            dataloaders['train'].sampler.set_epoch(epoch)
        improved_val = False
        for phase in ['train', 'val']:
            model.train(phase == 'train')
            running_loss, sample_count = 0.0, 0
            psnr_values = []
            for i_batch, data in enumerate(tqdm(dataloaders[phase], desc=phase, total=min(len(dataloaders[phase]), opt.batch_num[phase]), disable=not primary)):
                if i_batch >= opt.batch_num[phase]:
                    break
                inputs, labels = data['sinogram'], data['ndct']
                if opt.use_cuda:
                    inputs, labels = inputs.cuda(), labels.cuda()
                if phase == 'train':
                    optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = reconstruct(model if phase == 'train' else core, inputs, training=phase == 'train')
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                sample_count += inputs.size(0)
                if phase == 'val':
                    predictions = outputs.detach().cpu().numpy()
                    targets = labels.detach().cpu().numpy()
                    for prediction, target in zip(predictions, targets):
                        psnr_values.append(calc_psnr(prediction, target))
            if distributed:
                totals = torch.tensor([running_loss, sample_count, sum(psnr_values), len(psnr_values)],
                                      dtype=torch.float64, device=torch.cuda.current_device())
                torch.distributed.all_reduce(totals)
                running_loss, sample_count, psnr_sum, psnr_count = totals.tolist()
            else:
                psnr_sum, psnr_count = sum(psnr_values), len(psnr_values)
            if sample_count == 0:
                raise ValueError('No samples processed in {} phase'.format(phase))
            epoch_loss = running_loss / sample_count
            history[phase].append(epoch_loss)
            if phase == 'val':
                mean_psnr = float(psnr_sum / psnr_count)
                history['val_psnr'].append(mean_psnr)
                print('val Loss: {:.8f} | PSNR: {:.4f} dB'.format(epoch_loss, mean_psnr))
            else:
                print('train Loss: {:.8f}'.format(epoch_loss))
            if epoch_loss < min_loss[phase]:
                min_loss[phase] = epoch_loss
                if phase == 'val':
                    improved_val = True
                    if progressive:
                        core.finish_training_epoch(epoch + 1)
                    if primary:
                        torch.save(core.state_dict(), os.path.join(
                            opt.target_folder, 'Model_save', 'best_val_model_{}.pkl'.format(opt.net_name)))

        if progressive:
            core.finish_training_epoch(epoch + 1)
        if scheduler is not None:
            scheduler.step()
        # Keep the optimizer and best validation checkpoint from the same epoch.
        if improved_val and primary:
            torch.save(optimizer.state_dict(), os.path.join(
                opt.target_folder, 'Optimizer_save', 'backup_optimizer_{}.pkl'.format(opt.net_name)))
        for filename, value in [('min_loss', min_loss), ('losses', history)]:
            if not primary:
                continue
            with open(os.path.join(opt.target_folder, 'Loss_save', '{}_{}.dat'.format(filename, opt.net_name)), 'wb') as handle:
                pickle.dump(value, handle)

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Minimum train loss: {:.8f} | Minimum val loss: {:.8f}'.format(min_loss['train'], min_loss['val']))
    return history
