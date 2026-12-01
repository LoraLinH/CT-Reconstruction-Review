"""Validate RED fine-tuning checkpoints before loading any weights."""


def prepare_red_checkpoint(checkpoint, expected, direct=False):
    if not isinstance(checkpoint, dict):
        raise ValueError('Expected a state_dict or a checkpoint containing state_dict/model_state_dict')
    checkpoint = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
    if not isinstance(checkpoint, dict):
        raise ValueError('Invalid RED state_dict')
    state = {}
    for key, value in checkpoint.items():
        key = key[7:] if key.startswith('module.') else key
        # Older image-only DSigNet stored its backprojector at the top level.
        if key.startswith('BackProjNet.'):
            key = 'fbp.' + key
        state[key] = value
    if direct and 'fbp.BackProjNet.residual_scale' in state:
        raise ValueError('This is a weighted correction checkpoint, not direct interpolation. '
                         'Omit --red-l-direct or supply an unweighted RED-L checkpoint.')
    image_only = not any(key.startswith('SinogramNet.') for key in state)
    optional = {'sino_scale', 'image_scale', 'geometry_signature', 'red_l_only_epochs', 'red_l_stage'}
    missing = [key for key in expected if key not in state and key not in optional
               and not (image_only and key.startswith('SinogramNet.'))]
    extra = [key for key in state if key not in expected]
    mismatched = [key for key in state if key in expected
                  and getattr(state[key], 'shape', None) != getattr(expected[key], 'shape', None)]
    if missing or extra or mismatched:
        raise ValueError('Incompatible RED checkpoint. Missing: {}; unexpected: {}; shape mismatch: {}. '
                         'The backprojection architecture must match; no partial loading was performed.'
                         .format(missing, extra, mismatched))
    merged = dict(expected)
    merged.update(state)
    return merged, image_only, 'geometry_signature' in state
