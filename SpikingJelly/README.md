# GlAIder – Spiking Neural Network (SpikingJelly)

Training und Evaluierung des Spiking Neural Networks **GlAIder** zur Erkennung von Seilschäden anhand von Event-Kamera-Daten (Prophesee EVK3 / Sony IMX636).

## Projektstruktur

- `net.py` – Architektur des Spiking Neural Networks (`GlAIder`, 4 Conv2d+BatchNorm2d+LIFNode-Blöcke im Multi-Step-Modus).
- `dataset.py` – Lädt `.h5`-Event-Daten über `manifest.csv` und wandelt das Zeitfenster `[2 ms, 14 ms)` in 6 Zeitschritte à 2 ms auf einem 180×320-Raster (4×4-Binning, 2 Polaritätskanäle) um.
- `train_glaider.py` – Trainingsskript mit Validierung pro Epoche, CSV-Logging (`history.csv`) und automatischem Speichern des besten Checkpoints (`best.pt`).
- `viewer.py` / `viewer.html` – Lokaler Event-Viewer.

---

## 1. Voraussetzungen & Daten

`dataset.py` erwartet das Manifest unter:

```text
SpikingJelly/data/blender/data/blender_evk3_events/manifest.csv
```

Jede Zeile verweist auf eine `.h5`-Datei mit Events `[t, x, y, p]` (Auflösung 1280×720) sowie `split` (`train`, `val`, `test`) und `label` (`0` = intakt, `1` = beschädigt).

---

## 2. Virtuelle Umgebung einrichten

```powershell
cd SpikingJelly
python -m venv venv
.\venv\Scripts\python.exe -m pip install torch spikingjelly h5py numpy
```

**Hinweis für NVIDIA-GPUs (CUDA):**
Für deutlich schnelleres Training statt der CPU-Version PyTorch mit CUDA installieren (z. B. CUDA 12.4):

```powershell
.\venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\venv\Scripts\python.exe -m pip install spikingjelly h5py numpy
```

`train_glaider.py` erkennt eine verfügbare CUDA-GPU automatisch.

---

## 3. Pipeline kurz testen (optional)

Prüft Datenladen und einen Forward-Pass durch `GlAIder`:

```powershell
cd SpikingJelly
.\venv\Scripts\python.exe net.py
```

Erwartete Ausgabe:

```text
Eingabe: torch.Size([6, 2, 2, 180, 320]) Labels: tensor([...]) Ausgabe: torch.Size([2, 2])
```

---

## 4. Training starten

```powershell
cd SpikingJelly
.\venv\Scripts\python.exe train_glaider.py --epochs 15 --batch-size 8 --lr 0.001
```

### Parameter

| Parameter | Standard | Beschreibung & Empfehlung |
| --- | --- | --- |
| `--epochs` | `20` | Anzahl Trainingsdurchläufe über den `train`-Split |
| `--batch-size` | `2` | `8` (CPU) bzw. `16`–`32` (GPU) für stabilere `BatchNorm2d`-Statistiken und besseren Durchsatz |
| `--lr` | `0.001` | Adam-Lernrate (bei stark schwankendem Val-Loss ggf. auf `0.0005` reduzieren) |

---

## 5. Ergebnisse & Checkpoints

Jeder Lauf erstellt automatisch einen Zeitstempel-Ordner unter `SpikingJelly/runs/<YYYYMMDD_HHMMSS_ffffff>/`:

- **`history.csv`**: Metriken pro Epoche für `train` und `val` (`loss`, `accuracy`, `precision`, `recall`, `f1`, `tn`, `fp`, `fn`, `tp`).
- **`best.pt`**: Bester Checkpoint (höchster Validation-`F1` für Klasse `1 = damaged`, bei Gleichstand kleinerer `val_loss`). Enthält `epoch`, `model`, `optimizer` und `val`.

### Bestes Modell laden

```python
import torch
from net import GlAIder

ckpt = torch.load("runs/<LAUF>/best.pt", map_location="cpu")
model = GlAIder()
model.load_state_dict(ckpt["model"])
model.eval()
```
