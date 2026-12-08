"""python train.py [--epochs 5]. Without arguments run one diagnostic update."""
import argparse
import csv
from contextlib import closing
import random
import numpy as np
import torch
from model import CableNet, PROFILES, USE_SJ
from viewer import DATA, ROOT, Clip

STEP = 25000
WINDOW = 10 * STEP


def windows():
    positives, negatives = set(), []
    for csv_path in (DATA / "labels").glob("*.csv"):
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["label"] != "1":
                    continue
                path = DATA / row["filename"]
                a, b = int(row["start_us"]), int(row["end_us"])
                if b - a < WINDOW:
                    print("Zu kurz für 250 ms:", path.name, a, b)
                    continue
                for t in range(a, b-WINDOW+1, WINDOW//2):
                    positives.add((path, t, 1))
                positives.add((path, b-WINDOW, 1))
    for path in sorted((DATA / "intakt").glob("*.hdf5")):
        if "background" in path.stem.lower():
            continue
        clip = Clip(path)
        with closing(clip.file):
            negatives.extend((path, clip.origin+t, 0)
                             for t in range(0, clip.duration-WINDOW+1, WINDOW))
    if not positives or not negatives:
        raise ValueError("Beide Klassen benötigen vollständige 250-ms-Fenster.")
    return sorted(positives), negatives


def encode(path, t, label):
    c = Clip(path)
    with closing(c.file):
        if not c.origin <= t <= c.origin+c.duration-WINDOW:
            raise ValueError(f"Zeitstempel außerhalb der Aufnahme: {path}, {t}")
        e = c.events[c.lower(t):c.lower(t+WINDOW)]
    # Pool 5x5 sensor pixels per cell, preserving polarity and time.
    index = ((e["t"]-t)//STEP * 2 + e["p"]) * 144 + e["y"]//5
    index = index * 256 + e["x"]//5
    counts = np.bincount(index, minlength=10*2*144*256)
    return torch.from_numpy(counts.reshape(10, 2, 144, 256)).float().log1p_()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--profile", choices=PROFILES, default="base")
    parser.add_argument("--binary", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = random.Random(42)
    pos, neg = windows()
    model = CableNet(args.profile, args.binary)
    print("SpikingJelly" if USE_SJ else "PyTorch LIF", "Fenster + / -", len(pos), len(neg),
          "Parameter", sum(p.numel() for p in model.parameters()), flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for epoch in range(args.epochs or 1):
        rng.shuffle(pos)
        losses = []
        for sample in (pos if args.epochs else pos[:1]):
            x = torch.stack([encode(*sample), encode(*rng.choice(neg))], dim=1)
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([1, 0]))
            loss.backward()
            grad = model.features[0].conv[0].weight.grad
            if not torch.isfinite(loss) or not torch.isfinite(grad).all() or not grad.any():
                raise RuntimeError("Ungültiger Loss oder Gradient")
            optimizer.step()
            losses.append(loss.item())
        print(epoch+1, "Training loss", np.mean(losses), flush=True)
    if args.epochs:
        mode = "binary" if args.binary else "counts"
        torch.save(model.state_dict(), ROOT / f"cable_net_{args.profile}_{mode}.pt")


if __name__ == "__main__":
    main()
