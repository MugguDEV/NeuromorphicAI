"""CableDetector. Eingabe [Zeit, Batch, Polarität, Höhe, Breite]."""
from torch import nn
from snn_layers import Block, USE_SJ, fold_batch_norm

PROFILES = {"small": (8,16,32), "base": (16,32,64,128), "large": (32,64,128,256)}


class CableNet(nn.Module):
    def __init__(self, profile="small", binary=False):
        super().__init__()
        self.binary = binary
        channels = PROFILES[profile]
        a, b, c = channels[:3]

        # Jeder Block enthält Conv2d, BatchNorm2d und LIF.
        self.features = nn.Sequential(
            Block(2, a),
            Block(a, b),
            Block(b, c),
        )
        if len(channels) == 4:
            self.features.append(Block(c, channels[3]))

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(channels[-1] * 8, 2),
        )

    def forward(self, x):
        if self.binary:
            x = (x > 0).to(x.dtype)
        spikes = self.features(x)
        firing_rates = spikes.mean(dim=0)
        return self.head(firing_rates)

    def fold_batch_norm(self):
        return fold_batch_norm(self)
