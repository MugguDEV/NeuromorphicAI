"""CableDetector: independent event windows in [T,N,2,H,W] order."""
from importlib.util import find_spec
import torch
from torch import nn

USE_SJ = find_spec("spikingjelly") is not None
if USE_SJ:
    from spikingjelly.activation_based import neuron, surrogate


class TorchLIF(nn.Module):
    """tau=2, hard reset, detached reset and ATan surrogate."""
    def forward(self, sequence):
        v = 0.
        spikes = []
        for x in sequence:
            v = (v + x) * .5
            hard = (v >= 1).to(x.dtype)
            soft = torch.atan(torch.pi * (v - 1)) / torch.pi
            spikes.append(hard + (soft - soft.detach()))
            v = v * (1 - hard)
        return torch.stack(spikes)


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(inputs, outputs, 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(outputs))
        self.lif = (neuron.LIFNode(tau=2., detach_reset=True, step_mode="m",
                                   surrogate_function=surrogate.ATan())
                    if USE_SJ else TorchLIF())

    def forward(self, x):
        y = self.conv(x.flatten(0, 1)).unflatten(0, x.shape[:2])
        if USE_SJ:
            self.lif.reset()
        return self.lif(y)


def fold_batch_norm(model):

        """In-place inference conversion after loading weights and calling eval()."""
        if model.training:
            raise RuntimeError("Call eval() before folding")
        for block in model.features:
            if isinstance(block.conv, nn.Sequential):
                block.conv = torch.nn.utils.fuse_conv_bn_eval(*block.conv)
        return model
