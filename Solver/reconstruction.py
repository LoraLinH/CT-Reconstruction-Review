"""Adapt model outputs and preserve DICDNet's internal input gradients."""
import torch


def reconstruct(model, inputs, training=False):
    if training:
        result = model(inputs)
    elif callable(getattr(type(model), 'inference', None)):
        # DICDNet computes d fnet(X) / d X during inference. Its inference
        # method disables gradients around all other operations internally.
        with torch.enable_grad():
            result = model.inference(inputs)
        result = result.detach()
    else:
        with torch.no_grad():
            result = model(inputs)
    # DICDNet.forward returns (final image, intermediate X/A/F lists).
    # Supervise the final image using the existing MSE training objective.
    return result[0] if isinstance(result, (tuple, list)) else result
