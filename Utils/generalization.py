"""Frozen-weight transfer helpers; physical operators always belong to the target."""
import json
import math
import os


def reconstruction_diagnostics(prediction, reference):
    """Scalar diagnostics only, without clipping, rescaling, or saving images."""
    import numpy as np
    image = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(reference, dtype=np.float64)
    if image.shape != target.shape or image.ndim != 2:
        raise ValueError('Expected matching 2D reconstruction and reference')
    rows, cols = np.indices(image.shape)
    circle = ((rows - (image.shape[0]-1)/2)**2 +
              (cols - (image.shape[1]-1)/2)**2 <= (min(image.shape)/2)**2)
    error = image - target
    result = dict(reconstruction_min=float(image.min()), reconstruction_max=float(image.max()),
                  reconstruction_mean=float(image.mean()), reference_min=float(target.min()),
                  reference_max=float(target.max()), reference_mean=float(target.mean()),
                  rmse=float(np.sqrt(np.mean(error**2))),
                  relative_l2_error=float(np.linalg.norm(error) / max(np.linalg.norm(target), 1e-30)))
    for name, mask in (('inside_circle', circle), ('outside_circle', ~circle)):
        result[name + '_rmse'] = float(np.sqrt(np.mean(error[mask]**2))) if mask.any() else None
    return result


def transfer_state(checkpoint, target):
    source = checkpoint.get('state_dict', checkpoint)
    state = dict(source)
    # These describe operators, not learned weights. Keep target metadata so
    # strict model loaders can still reject all parameter/architecture mismatches.
    for key in target:
        if key.endswith(('geometry_signature', 'projector_signature')):
            state[key] = target[key].clone()
    return state


def save_report(metrics, args, opt, geo, sparse_config=None):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (int, float)):
            return value if math.isfinite(value) else str(value)
        return value
    report = dict(model=opt.net_name, checkpoint=args.checkpoint,
                  generalization=args.generalization, geometry=geo['mode'],
                  fan_preset=getattr(args, 'fan_preset', 'original'),
                  geometry_parameters=getattr(opt, 'geometry_parameters', {}),
                  low_dose=opt.low_dose, views=geo['views'],
                  detector_spacing=geo['dDetecU'], angle_end=geo['end_angle'],
                  acquisition_views=geo['views'] if sparse_config is None else sparse_config['input_views'],
                  interpolation=None if sparse_config is None else sparse_config['method'],
                  root_path=opt.root_path, test_folders=opt.TestFolder,
                  seed=args.seed, metrics=metrics,
                  acquisition='projection of low-dose image' if opt.low_dose else 'projection of normal-dose image')
    os.makedirs(opt.target_folder, exist_ok=True)
    with open(os.path.join(opt.target_folder, 'metrics.json'), 'w', encoding='utf-8') as handle:
        json.dump(clean(report), handle, indent=2, allow_nan=False)
