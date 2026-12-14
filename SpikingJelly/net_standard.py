from torch import nn


class GlAIderStandard(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # in_channels = 2 für ON- und OFF-Events der Prophesee-Kamera
            nn.Conv2d(in_channels=2, out_channels=16, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Kombiniert Merkmale (z. B. intakter Spleiß vs. tatsächliche Beschädigung)
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            # 128 x 2 x 4 -> 1024; 0: intakt, 1: beschädigt
            nn.Linear(1024, 2),
        )

    def forward(self, x):
        # Erwartet [T, N, C, H, W] aus dataset.py
        if x.ndim == 5:
            t, n, c, h, w = x.shape
            out = self.net(x.reshape(t * n, c, h, w))
            return out.reshape(t, n, -1).mean(dim=0)
        # Fallback, falls ein einzelner Frame-Batch [N, C, H, W] übergeben wird
        return self.net(x)


if __name__ == "__main__":
    import torch
    from dataset import get_loader

    model = GlAIderStandard().eval()
    frames, labels = next(iter(get_loader("train", batch_size=2)))
    with torch.no_grad():
        output = model(frames)
    print("Eingabe:", frames.shape, "Labels:", labels, "Ausgabe:", output.shape)