"""RED-L training stages; epoch is zero-based."""
STAGES = ('RED only / linear FBP', 'L only / RED frozen', 'end-to-end RED + L')


def red_l_stage(epoch, warmup_epochs=2, l_only_epochs=2):
    if min(epoch, warmup_epochs, l_only_epochs) < 0:
        raise ValueError('Epoch and stage durations must be nonnegative')
    if epoch < warmup_epochs:
        return 0
    if epoch < warmup_epochs + l_only_epochs:
        return 1
    return 2
