

import pickle
import os
import json
import torch
import time 
from torch.autograd import Variable 
import scipy.io
from Datasets.imageProcess import DeMayoTrans, DeSinoTrans
import re
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
from Datasets.utils import calc_nmse, calc_psnr
from Datasets.cal_fsim import FeatureSIM
from tqdm import tqdm
from Solver.reconstruction import reconstruct
import cv2
# from skimage.metrics import peak_signal_noise_ratio as psnr


def test_model(dataloaders, model, criterion=None, opt=None):

    model.eval()
    nmse = []
    psnr = []
    fsim2 = []
    ssr_baseline = {'psnr': [], 'nmse': [], 'fsim2': []} if getattr(opt, 'net_name', '') == 'SSR' else None
    diagnostic_path = None
    if getattr(opt, 'net_name', '') in ('MRFBP', 'MRFBP_PARALLEL'):
        os.makedirs(opt.target_folder, exist_ok=True)
        diagnostic_path = os.path.join(opt.target_folder, 'reconstruction_diagnostics.jsonl')
        with open(diagnostic_path, 'w', encoding='utf-8'):
            pass

    post_recon_trans_img = DeMayoTrans(opt.WaterAtValue, trans_style='image')
    # post_recon_trans_sino = DeSinoTrans(trans_style='sino')
    for i_batch, data in enumerate(tqdm(dataloaders['test'])):
        if i_batch == opt.batch_num['test']:
            break
        inputs, labels = data['sinogram'], data['ndct']

        # torch.cuda.reset_peak_memory_stats()

        if opt.use_cuda:  # wrap them in Variable
            labels = Variable(labels).cuda()
            inputs = Variable(inputs).cuda()
        else:
            labels = Variable(labels)
            inputs = Variable(inputs)

        outputs = reconstruct(model, inputs)

        if getattr(opt, 'save_reconstructions', False):
            directory = os.path.join(opt.target_folder, 'reconstructions')
            os.makedirs(directory, exist_ok=True)
            np.savez_compressed(os.path.join(directory, 'batch_{:05d}.npz'.format(i_batch)),
                                reconstruction=outputs.detach().cpu().numpy(),
                                reference=labels.detach().cpu().numpy())

        for batch_index, (prediction, target) in enumerate(zip(outputs.detach().cpu().numpy(), labels.detach().cpu().numpy())):
            final_output, final_labels = prediction[0], target[0]
            if diagnostic_path is not None:
                from Utils.generalization import reconstruction_diagnostics
                diagnostics = reconstruction_diagnostics(final_output, final_labels)
                diagnostics['sample_index'] = len(psnr)
                with open(diagnostic_path, 'a', encoding='utf-8') as handle:
                    handle.write(json.dumps(diagnostics, allow_nan=False) + '\n')
                if not psnr:
                    print('MR-FBP scalar diagnostics: {}'.format(diagnostics))
                    if getattr(opt, 'mrfbp_debug', False):
                        projector = model.projector
                        debug_path = os.path.join(opt.target_folder, 'mrfbp_debug_first_sample.npz')
                        np.savez_compressed(debug_path, measured=inputs[0, 0].detach().cpu().numpy(),
                                            reconstruction=final_output, reference=final_labels)
                        runtime = dict(numpy_version=np.__version__,
                                       astra_version=getattr(projector.astra, '__version__', 'unknown'),
                                       geometry=model.geo,
                                       normalization_length=projector.length_unit,
                                       output_support=opt.mrfbp_output_support,
                                       linear_bins=opt.mrfbp_linear_bins, rcond=opt.mrfbp_rcond)
                        with open(os.path.join(opt.target_folder, 'mrfbp_debug_runtime.json'),
                                  'w', encoding='utf-8') as handle:
                            json.dump(runtime, handle, indent=2)
                        print('MR-FBP debug sample: {}'.format(debug_path))
            data_range = np.ptp(final_labels)
            scale = data_range if data_range > 0 else 1.0
            final_output2 = np.clip((final_output - np.min(final_labels)) / scale, 0, 1) * 255
            final_labels2 = (final_labels - np.min(final_labels)) / scale * 255
            nmse.append(calc_nmse(final_output, final_labels))
            psnr.append(calc_psnr(final_output, final_labels))
            fsim2.append(FeatureSIM(final_labels2, final_output2)[0])
            if ssr_baseline is not None:
                noisy = getattr(model, 'last_input_fbp', model.last_noisy_fbp)[batch_index, 0]
                noisy_scaled = np.clip((noisy-np.min(final_labels))/scale, 0, 1)*255
                ssr_baseline['psnr'].append(calc_psnr(noisy, final_labels))
                ssr_baseline['nmse'].append(calc_nmse(noisy, final_labels))
                ssr_baseline['fsim2'].append(FeatureSIM(final_labels2, noisy_scaled)[0])


    '''
    save_dir = r'E:\new01\TMI_kernel\ModelResults\{}.txt'.format(opt.net_name)
    with open(save_dir, 'w') as f:
        for p in psnr:
            f.write(str(p))
            f.write('\n')
        f.write('---------------\n')
        for n in nmse:
            f.write(str(n))
            f.write('\n')
        f.write('---------------\n')
        for fs in fsim2:
            f.write(str(fs))
            f.write('\n')
    '''

    if not psnr:
        raise ValueError('No test samples processed. Check the dataset path and test batch limit.')
    psnr_rlt_avg = sum(psnr) / len(psnr)
    nmse_rlt_avg = sum(nmse) / len(nmse)
    fsim2_rlt_avg = sum(fsim2) / len(fsim2)

    psnr_rlt_std = np.std(np.array(psnr))
    nmse_rlt_std = np.std(np.array(nmse))
    fsim2_rlt_std = np.std(np.array(fsim2))

    print('# Validation # PSNR: {:.4e}:'.format(psnr_rlt_avg))
    print('# Validation # NMSE: {:.4e}:'.format(nmse_rlt_avg))
    print('# Validation # FSIM2: {:.4e}:'.format(fsim2_rlt_avg))

    print('# Validation # PSNR_STD: {:.4e}:'.format(psnr_rlt_std))
    print('# Validation # NMSE_STD: {:.4e}:'.format(nmse_rlt_std))
    print('# Validation # FSIM2_STD: {:.4e}:'.format(fsim2_rlt_std))
    metrics = {'psnr': psnr_rlt_avg, 'nmse': nmse_rlt_avg, 'fsim2': fsim2_rlt_avg}
    if ssr_baseline is not None:
        metrics['input_fbp'] = {key: float(np.mean(values)) for key, values in ssr_baseline.items()}
        metrics['noisy_fbp'] = metrics['input_fbp']  # compatibility alias for older report readers
        print('# Input-projection FBP (no additional noise) # {}'.format(metrics['input_fbp']))
    return metrics
