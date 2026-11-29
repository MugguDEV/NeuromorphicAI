# Conversation Handoff – Glider Rope Event-Camera Classifier (SNN + Blender Simulation)

> **Ursprüngliche Antigravity-Conversation:** `da98ba68-e547-4d4a-953e-d07e7e89314e` (*„Event-Kamera Segelflieger Startkabel Datensuche“*)  
> **Übernommen am:** 2026-11-29  
> **Ziel-Repository:** `MugguDEV/NeuromorphicAI` (`glider-rope-event-classifier/`)

Diese Datei fasst den kompletten bisherigen Arbeitsstand zusammen, sodass in einer neuen Conversation direkt im Antigravity-Projekt `MugguDEV/NeuromorphicAI` nahtlos weitergearbeitet werden kann.

---

## 1. Projektziel & Ziel-Hardware

- **Aufgabe:** Erkennung von Verschleiß und Beschädigungen an Kunststoff-/Dyneema-Startseilen (*Winchcables*) für Segelflugzeuge mithilfe einer Event-basierten Kamera und eines **Spiking Neural Networks (SNN)** (plus CNN-Baseline).
- **Ziel-Kamera:** **Prophesee Evaluation Kit v3 (`EVK3 - IMX636 720P-CD-CS-MOUNT`)**
  - Sensor: Sony/Prophesee IMX636, `1280 × 720`, `4.86 µm` Pixel Pitch, aktive Fläche `6.22 × 3.50 mm` (1/2.5"), CS-Mount (C-Mount über 5 mm Adapter), `>120 dB` HDR.
  - Real-World-Setup: Abstand Kamera ↔ Seil ca. **50 cm – 1 m**, Start auf grüner Wiese bei natürlichem Tageslicht, Zugfahrzeug ca. **30 km/h** (~`8.33 m/s`).

---

## 2. Bereits implementierte & verifizierte Pipeline

Alle Dateien liegen in `glider-rope-event-classifier/`:

- **Konfiguration:** `configs/default.yaml` (`model.arch: "snn"`, `snn_steps: 6`, `128×96`, DVS-Physik, Pretraining/Fine-Tuning)
- **Datenbeschaffung & Splits:** `src/data_acquisition.py` (Aalborg Synthetic Fibre Ropes Mendeley `by9wy6fxsr` v2: `normal.zip` + `Strand Coreout.zip`, `extra.zip` standardmäßig ausgeschlossen; leakage-freie kontiguierliche Splits mit `guard_gap=5` pro Subtyp)
- **Synthetische Seildefekte & Bewegung:** `src/synthetic_defects.py` (`fray_chafing`, `cut_strand`, `necking_wear`), `src/rope_motion.py` (skalen-, hintergrund- und helligkeitsnormierte horizontale Seilbewegung)
- **DVS-Simulation & Event-I/O:** `src/dvs_simulator.py` (`v2e`-kompatibler physikalischer DVS-Simulator + optionaler externer `v2e`-CLI-Wrapper), `src/event_io.py` (`.h5`, `.npz`, `.csv`, Pure-Python Prophesee `.dat`, optional `.raw` via `metavision_core` und `.aedat4`)
- **Repräsentation & Dataset:** `src/representations.py` (Equal-Event-Count `(T, 2, H, W)` Spike-Tensoren & 7-Kanal Voxel+Hist), `src/dataset.py` (physikalisch konsistente Augmentierungen inkl. Zeitumkehr mit Polaritäts-Flip)
- **Modelle:**
  - `src/snn_model.py`: `SpikingEventRopeNet` (Standard, `48.026` Parameter, `PLIFNode` + `ATanSurrogate`, TET-Loss, SOP-vs-MAC-Schätzung)
  - `src/model.py`: `EventRopeNet` (CNN-Baseline, `63.986` Parameter)
- **Training, Evaluation & Streaming-Inferenz:** `src/generate_dataset.py`, `src/train_pretrain.py`, `src/train_finetune.py`, `src/evaluate.py`, `src/infer_stream.py`
- **Demo-Skripte & Tests:** `scripts/create_dummy_real_dataset.py`, `scripts/export_event_stream_demo.py`, `tests/test_pipeline.py` (9/9 Unit-Tests bestanden)

### Verifizierte Benchmark-Ergebnisse (lokaler Trainingsstand)

| Modell | Leakage-freier Test (`n=144`) | Subsets | Effizienz (CPU) |
| :--- | :--- | :--- | :--- |
| **`SpikingEventRopeNet` (SNN, Default)** | **ROC-AUC `0.9742`**, PR-AUC `0.9748`, Recall `0.9722`, Spec `0.7778` | `real_coreout`: AUC `0.9950` / Rec `1.0000`<br>`synth_wear`: AUC `0.9533` / Rec `0.9444` | Ø PLIF-Feuerrate `15.02%`, SOP/MAC `19.4%` (`5.16M` vs `26.63M`), `16.40 ms/Window` |
| **`EventRopeNet` (CNN-Baseline)** | **ROC-AUC `0.9840`** | – | `3.70 ms/Window` |

- **Domain-Shift-Demo (`160×120` Pseudo-Real-Test):** SNN Zero-Shot `AUC 0.9300` / Spec `0.50` → nach Fine-Tuning `AUC 0.9400` / Spec `0.80` / Recall `1.00` / F1 `0.9091`.
- **Hinweis zu großen Dateien:** Rohdaten (`data/`, ~3,07 GB) und Checkpoints/Demo-Streams (`outputs/`, ~10,5 MB) sind per `.gitignore` vom Git-Repo ausgeschlossen und liegen lokal weiterhin im ursprünglichen Scratch-Ordner (`C:\Users\jehop\.gemini\antigravity\scratch\glider-rope-event-classifier`) bzw. lassen sich über `src/generate_dataset.py` und `src/train_pretrain.py` reproduzieren.

---

## 3. Nächster offener Meilenstein: Blender-4.x-Simulation für Prophesee EVK3 IMX636

Der vollständige Umsetzungsplan liegt in:
- `docs/blender_prophesee_evk3_imx636_plan.md`

**Noch nicht gestartet:** Die eigentliche Implementierung unter `blender_sim/` wartet auf die Beantwortung der **6 offenen Fragen** am Ende von `docs/blender_prophesee_evk3_imx636_plan.md`:
1. Verwendetes **Objektiv (Brennweite in mm, Blende)** am CS-Mount der EVK3-IMX636
2. **Seil-Spezifikation** (Durchmesser, Farbe, Flechtart/Material, z. B. Dyneema 4–5 mm)
3. **Kameraperspektive & Hintergrund** (Seitenansicht vs. leicht von unten/oben, Gras/Himmel/Fahrzeug sichtbar?)
4. **Priorisierte Schadensklassen** (z. B. Ausfransung, Litzenriss, Quetschung/Mantelbruch, Knoten/Spleiß)
5. **Ziel-Datenmenge & Render-Hardware** (Anzahl Clips/Sekunden, lokale CPU/GPU oder Render-Server/Colab?)
6. **Ziel-Eventformat** (`.h5` für direktes PyTorch/SNN-Training vs. `.dat`/`.raw` für Metavision Studio)
