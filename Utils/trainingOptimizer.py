"""Reduce only RED-L's interpolation learning rate; other models keep their rate."""
RESTORED_MODELS = {'LInFBP_L', 'LInFBP_L_90to360', 'LInFBP_fast', 'LEARN_L'}


def build_optimizer(model, model_name, linfbp_lr=5e-6):
    from torch.optim import RMSprop
    groups = []
    named = list(model.named_parameters())
    for learned in (False, True):
        selected = [(name, parameter) for name, parameter in named
                    if (model_name == 'RED_L' and
                        name.startswith('fbp.BackProjNet.project.')) == learned]
        if selected:
            groups.append(dict(params=[p for _, p in selected],
                               param_names=[name for name, _ in selected],
                               linfbp_group=learned, restore_original_lr=model_name in RESTORED_MODELS,
                               lr=linfbp_lr if learned else 2e-5))
    return RMSprop(groups, lr=2e-5, momentum=.9, weight_decay=0.)


def restore_optimizer(optimizer, saved, model, linfbp_lr=5e-6):
    """Match states by name, or by original model order for old single-group saves."""
    old_groups = saved['param_groups']
    names = [name for name, _ in model.named_parameters()]
    if all('param_names' in group for group in old_groups):
        pairs = [(name, index, group) for group in old_groups
                 for name, index in zip(group['param_names'], group['params'])]
    elif len(old_groups) == 1 and len(old_groups[0]['params']) == len(names):
        pairs = [(name, index, old_groups[0]) for name, index in zip(names, old_groups[0]['params'])]
    else:
        raise ValueError('Cannot map optimizer parameters: expected named groups or the legacy single group')
    by_name = {name: (index, group) for name, index, group in pairs}
    current = optimizer.state_dict()
    current_names = [name for group in current['param_groups'] for name in group['param_names']]
    if len(by_name) != len(pairs) or set(by_name) != set(current_names):
        raise ValueError('Optimizer parameter names do not match the current model')
    restored_state, restored_groups = {}, []
    for group in current['param_groups']:
        source = by_name[group['param_names'][0]][1]
        restored = dict(source)
        restored.update(params=group['params'], param_names=group['param_names'],
                        linfbp_group=group['linfbp_group'],
                        restore_original_lr=group.get('restore_original_lr', False))
        if group['linfbp_group']:
            restored['lr'] = linfbp_lr
            if 'initial_lr' in restored:
                restored['initial_lr'] = linfbp_lr
        elif group.get('restore_original_lr') and any(g.get('linfbp_group') for g in old_groups):
            # Undo the mistakenly reduced rates from the previous update. If
            # the old model also had a body, retain its original saved rate.
            base = next((g for g in old_groups if not g.get('linfbp_group')), None)
            restored['lr'] = base['lr'] if base is not None else 2e-5
            if 'initial_lr' in restored:
                restored['initial_lr'] = base.get('initial_lr', 2e-5) if base is not None else 2e-5
        restored_groups.append(restored)
        for name, index in zip(group['param_names'], group['params']):
            old_index = by_name[name][0]
            if old_index in saved['state']:
                restored_state[index] = saved['state'][old_index]
    optimizer.load_state_dict(dict(state=restored_state, param_groups=restored_groups))


def print_learning_rates(optimizer):
    for group in optimizer.param_groups:
        print('{} learning rate: {:.8g}'.format('LInFBP interpolation' if group.get('linfbp_group')
                                               else 'Other networks', group['lr']))
