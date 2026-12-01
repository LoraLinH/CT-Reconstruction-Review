"""RED-only linear FBP warmup, frozen-RED L training, then end-to-end RED-L."""
from Model.RED import RED
import torch
from Solver.redTrainingSchedule import red_l_stage, STAGES


class RED_L(RED):
    def __init__(self, geo, opt=None):
        super().__init__(geo, opt)
        self.register_buffer('red_l_only_epochs', torch.tensor(
            getattr(opt, 'red_l_only_epochs', 2), dtype=torch.long))
        self.register_buffer('red_l_stage', torch.tensor(0, dtype=torch.long))
        self.set_training_epoch(0)

    def _build_fbp(self, geo, opt):
        from Model.model_fbp_L import FBP_L
        fbp = FBP_L(geo, opt)
        # Unlike standalone LInFBP-L, both RED networks can learn in warmup.
        fbp.BackProjNet.warmup_epochs.fill_(getattr(opt, 'linfbp_warmup_epochs', 2))
        fbp.set_training_epoch(0)
        return fbp

    def get_training_epoch(self):
        return self.fbp.get_training_epoch()

    def set_training_epoch(self, epoch):
        scale = self.fbp.set_training_epoch(epoch)
        for parameter in self.fbp.parameters():
            parameter.grad = None
        stage = red_l_stage(epoch, int(self.fbp.BackProjNet.warmup_epochs.item()),
                            int(self.red_l_only_epochs.item()))
        self.red_l_stage.fill_(stage)
        self._apply_red_stage(stage)
        return scale

    def _apply_red_stage(self, stage):
        self._red_frozen = stage == 1
        for network in (self.SinogramNet, self.SpatialNet):
            for parameter in network.parameters():
                parameter.requires_grad_(not self._red_frozen)
                # Old RMSprop momentum must not update newly frozen weights.
                parameter.grad = None
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if mode and getattr(self, '_red_frozen', False):
            # eval() bypasses unnecessary RED activation checkpointing. Keep
            # autograd through SpatialNet's INPUT so that L still learns.
            self.SinogramNet.eval()
            self.SpatialNet.eval()
        return self

    def get_training_stage(self):
        return STAGES[int(self.red_l_stage.item())]

    def load_state_dict(self, state_dict, strict=True):
        result = super().load_state_dict(state_dict, strict=strict)
        self._apply_red_stage(int(self.red_l_stage.item()))
        return result

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Old direct-switch weights remain valid. Missing stage metadata uses
        # this run's configured duration; existing new checkpoints restore it.
        duration_key, stage_key = prefix + 'red_l_only_epochs', prefix + 'red_l_stage'
        if duration_key not in state_dict:
            state_dict[duration_key] = self.red_l_only_epochs.detach().clone()
        duration = int(state_dict[duration_key].item())
        if duration < 0:
            error_msgs.append('Invalid RED-L L-only duration in checkpoint')
        if stage_key not in state_dict:
            completed = state_dict.get(prefix + 'fbp.BackProjNet.completed_epochs')
            warmup = state_dict.get(prefix + 'fbp.BackProjNet.warmup_epochs')
            epoch = max(int(completed.item()) - 1, 0) if completed is not None else 0
            stage = red_l_stage(epoch, int(warmup.item()) if warmup is not None else 2, max(duration, 0))
            state_dict[stage_key] = self.red_l_stage.new_tensor(stage)
        if int(state_dict[stage_key].item()) not in (0, 1, 2):
            error_msgs.append('Invalid RED-L training stage in checkpoint')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def finish_training_epoch(self, completed_epochs):
        self.fbp.finish_training_epoch(completed_epochs)


class RED_L_Direct(RED_L):
    """Legacy alias for the same direct-replacement training protocol."""
    # Legacy flag now follows the same two-epoch hard-switch protocol.

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if prefix + 'fbp.BackProjNet.residual_scale' in state_dict:
            error_msgs.append('Weighted RED-L checkpoint cannot be used as direct interpolation. '
                             'Start a new run using the hard-switch protocol.')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)


class RED_L_Fixed(RED_L):
    """Legacy flag now follows the same two-epoch hard-switch protocol."""
