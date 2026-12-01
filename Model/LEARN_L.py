"""LEARN with ordinary FBP warmup followed by direct LInFBP-L replacement."""
import torch

from Model.LEARN import LEARN
from Model.model_fbp_L import FBP_L


class LEARN_L(LEARN):
    def _build_fbp(self, geo, opt):
        # Consume the same initialization RNG as ordinary LEARN, then isolate
        # the extra interpolation MLP so equal seeds give identical CNNs.
        baseline = super()._build_fbp(geo, opt)
        del baseline
        with torch.random.fork_rng(devices=[]):
            fbp = FBP_L(geo, opt)
        fbp.BackProjNet.warmup_epochs.fill_(getattr(opt, 'linfbp_warmup_epochs', 2))
        fbp.set_training_epoch(0)
        return fbp

    def get_training_epoch(self):
        return self.fbp.get_training_epoch()

    def set_training_epoch(self, epoch):
        return self.fbp.set_training_epoch(epoch)

    def finish_training_epoch(self, completed_epochs):
        self.fbp.finish_training_epoch(completed_epochs)
