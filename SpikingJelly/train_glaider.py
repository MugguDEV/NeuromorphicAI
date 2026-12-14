"""GlAIder mit Blender-Daten trainieren und pro Epoche validieren."""
import argparse
import csv
import math
from datetime import datetime
from pathlib import Path

import torch
from spikingjelly.activation_based import functional

from dataset import get_loader
from net import GlAIder


def run_epoch(model, loader, device, optimizer=None):
    """Ohne Optimizer wird nur validiert."""
    training = optimizer is not None
    model.train(training)
    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    confusion = torch.zeros(4, dtype=torch.long)

    for frames, labels in loader:
        functional.reset_net(model)
        frames, labels = frames.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(frames)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Ungültiger Loss")
            if training:
                loss.backward()  # Backpropagation über alle sechs Zeitschritte
                optimizer.step()

        total_loss += loss.item() * labels.numel()
        predictions = logits.detach().argmax(dim=1)
        confusion += torch.bincount((2 * labels + predictions).cpu(), minlength=4)
        del loss, logits

    functional.reset_net(model)
    tn, fp, fn, tp = confusion.tolist()
    n = tn + fp + fn + tp
    if not n:
        raise ValueError("Leere Datenmenge")
    return dict(loss=total_loss/n, accuracy=(tp+tn)/n,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), tn=tn, fp=fp, fn=fn, tp=tp)


def fit(model, train_loader, val_loader, device, epochs, lr, weight_decay, output):
    output.mkdir(parents=True, exist_ok=False)
    print(f"Gerät: {device} | Ausgabe: {output}", flush=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best = (-1., -math.inf)
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as file:
        for epoch in range(1, epochs + 1):
            train = run_epoch(model, train_loader, device, optimizer)
            val = run_epoch(model, val_loader, device)
            row = {"epoch": epoch}
            for split, metrics in (("train", train), ("val", val)):
                row.update({f"{split}_{k}": v for k, v in metrics.items()})
            if epoch == 1:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()

            # Schäden sind Klasse 1. Bei gleichem F1 gewinnt der kleinere Loss.
            score = (val["f1"], -val["loss"])
            improved = score > best
            if improved:
                tmp = output / "best.tmp"
                torch.save(dict(epoch=epoch, model=model.state_dict(),
                                optimizer=optimizer.state_dict(), val=val), tmp)
                tmp.replace(output / "best.pt")
                best = score
            print(f"{epoch}/{epochs} | Train Loss {train['loss']:.4f} | "
                  f"Val Loss {val['loss']:.4f} | F1 {val['f1']:.3f} | "
                  f"Recall {val['recall']:.3f}" + (" | best.pt" if improved else ""),
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)  # ← hier
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr < math.inf:
        parser.error("Epochen, Batchgröße und Lernrate müssen positiv sein.")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(__file__).resolve().parent / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fit(GlAIder(), get_loader("train", args.batch_size), get_loader("val", args.batch_size),
        device, args.epochs, args.lr, args.weight_decay, output)
