"""Epoch schedule independent of torch, also used by workflow checks."""


def interpolation_scale(epoch, warmup_epochs=2, ramp_epochs=5):
    if epoch < 0 or warmup_epochs < 0 or ramp_epochs <= 0:
        raise ValueError('epoch/warmup must be nonnegative and ramp_epochs must be positive')
    if epoch < warmup_epochs:
        return 0.0
    return 1.0  # Hard switch. ramp_epochs is accepted only for compatibility.
