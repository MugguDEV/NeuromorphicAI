# Event-basierte Segelflug-Windenseil-Schadenserkennung (Spiking Neural Network)

Vollständige End-to-End-Pipeline zur **Pretraining → Fine-Tuning → Stream-Inferenz**-Erkennung von Beschädigungen an Kunststoff-Startseilen (z. B. Dyneema / HMPE) mittels Event-basierter Kamera (Dynamic Vision Sensor, DVS) und einem **neuromorphen Spiking Neural Network (`SpikingEventRopeNet`, Standardarchitektur)** sowie einem klassischen Event-CNN (`EventRopeNet`) als Vergleichs-Baseline.

Das System arbeitet zweistufig:
1. **Pretraining auf synthetischen Event-Daten:** Kombination aus realen hochauflösenden Kunststoffseil-Aufnahmen des Aalborg-Datensatzes (`normal.zip` + `Strand Coreout.zip`, ohne `extra.zip`) sowie prozedural erzeugten segelflugtypischen Verschleißbildern (`fray_chafing` / Faserpelz, `cut_strand` / Litzenriss, `necking_wear` / Einschnürung), angetrieben durch eine skalen-, geschwindigkeits- und helligkeitsnormalisierte Seilbewegungssimulation und ein `v2e`-kompatibles physikalisches DVS-Sensormodell.
2. **Zweiphasiges Fine-Tuning & Kalibrierung:** Übertragung des vortrainierten `SpikingEventRopeNet` auf eigene echte Teststand- oder Windenaufnahmen (`.h5`, `.npz`, `.csv`, Prophesee `.dat`/`.raw`, iniVation `.aedat4`) inkl. Schwellwertkalibrierung auf sicherheitskritischen Damage-Recall (`>= 95 %`).

---

## Neuromorphe SNN-Architektur (`SpikingEventRopeNet`)

- **Geschwindigkeitsinvariante Spike-Codierung (`events_to_spike_tensor`):** Chronologisch sortierte Events werden über *Equal-Event-Count Temporal Binning* in `T = 6` diskrete Zeitschritte (`(T, 2, H, W)` für `[ON, OFF]`) aufgeteilt. Jeder SNN-Zeitschritt erhält exakt `N / T` aufeinanderfolgende Events — unabhängig von der Seilgeschwindigkeit.
- **Parametric Leaky Integrate-and-Fire (`PLIFNode`) & ATan-Surrogate-Gradienten:** Native PyTorch-Implementierung (ohne externe SNN-Bibliotheken) mit kanalweise lernbarer Membran-Zeitkonstante (`tau`), Soft-Reset, streng binären Ausgangsspikes (`{0, 1}`) und Arctangent-Surrogate-Gradienten für Backpropagation Through Time.
- **SEW-ADD Depthwise-Separable Spiking Residual Blocks (`SpikingDSResBlock`):** Effiziente räumlich-zeitliche Spiking-Faltungsblöcke mit spike-basierter Residual-Addition und per-Zeitschritt-Avg+Max-Pooling (damit kleine lokale Faseranrisse nicht durch Global-Average-Pooling verwässert werden).
- **Temporal Efficient Training (`tet_loss`):** Kombiniert Cross-Entropy über den zeitlichen Mittelwert mit den Einzel-Zeitschritt-Losses, sodass jeder Zeitschritt `t = 0..5` frühzeitig zur Schadensentscheidung beiträgt.

---

## Projektstruktur

```text
glider-rope-event-classifier/
├── blender_sim/
│   ├── sim_config.yaml                # Prophesee EVK3 (IMX636) Optik-, Zugfahrzeug-30-km/h-Kinematik- & 4-Kabelarten-Konfig
│   ├── rope_builder.py                # 4 prozedurale 3D-Seilarten (Dyneema 12-Braid, Kernmantel, 3-Strang PP, 6-Litz Stahlseil)
│   ├── defect_generator.py            # Alle 6 Klassen angepasst auf Polymer & Stahl (inkl. Fleischhaken & Korbbildung)
│   ├── meadow_world.py                # Nishita-Sonnenlicht, bewegte 50x50m-Flugplatzwiese (Optical Flow), 3D-Gras & Horizont
│   ├── camera_rig.py                  # EVK3 CS-Mount-Kamera (6,2208x3,4992 mm, 4,86 µm), DoF & 6-DoF-Fahrzeugkinematik
│   ├── render_clip.py                 # Headless Blender-4.x-Renderer (Linear OpenEXR HDR + 3D->2D BBox GT)
│   ├── exr_to_prophesee.py            # Linear-EXR -> IMX636 Events (.h5 & Prophesee .dat) + Trail/ERC + Cleanup
│   └── run_batch.py                   # Batch-Orchestrierung (stratifiziert über 4 Kabelarten x 6 Klassen) & Previews (PNG/GIF)
├── configs/
│   └── default.yaml                   # Zentrale Konfiguration (model.arch: "snn", DVS-Physik, Training)
├── data/
│   ├── raw_mendeley/                  # Heruntergeladene Mendeley-Defect-ZIPs (extra.zip, Strand Coreout.zip)
│   ├── synthetic_events/              # Generierte v2e-kompatible .h5-Clips + manifest.csv
│   ├── blender_evk3_events/           # Aus Blender 4.x generierte EVK3-IMX636-Clips (.h5, .dat, *_gt.json, manifest.csv)
│   ├── real_events/                   # Zielordner für eure eigenen echten Event-Aufnahmen (intact/ & damaged/)
│   └── real_events_demo/              # Domänenverschobenes 160x120 Demo-Testset + kontinuierlicher Stream
├── outputs/
│   ├── checkpoints/                   # snn_pretrained_best.pt, snn_finetuned_demo_best.pt (+ CNN-Baselines)
│   └── visualizations/                # Spike-Aktivität, Grad-CAM, Lernkurven, Stream-Timeline
├── docs/
│   ├── SCRIPTS_GUIDE.md               # Ausführliche Anleitung & CLI-Referenz zu allen Skripten
│   ├── blender_prophesee_evk3_imx636_plan.md
│   └── CONVERSATION_HANDOFF.md
├── scripts/
│   ├── show_imx636_feed.py            # Dual-Kamera Live-Feed & Synchronisierter Recorder (IMX636 Event .h5/.dat/.raw/.npz/.csv + USB RGB .mp4)
│   ├── play_recording.py              # Synchronisierter Dual-Player (Event + RGB nebeneinander) für Aufnahmen (.h5, .dat, .raw, .npz, .csv, .aedat4)
│   ├── preview_events_video.py        # Rendert GIF-/MP4-Video-Previews aus Event-Dateien (.h5, .dat, .npz, .csv, .raw) & Manifesten
│   ├── export_event_stream_demo.py    # Erzeugt 3x4-Storyboard, 3D-Event-Wolke, animiertes GIF & SNN-Demo-Streams
│   └── create_dummy_real_dataset.py   # Erzeugt domänenverschobenes Testset & 1,1s-Windenstream
├── viewer.py                          # Shortcut-Entrypoint für scripts/show_imx636_feed.py
├── src/
│   ├── config.py                      # YAML-Konfigurationslader
│   ├── data_acquisition.py            # Mendeley-Download & leckagefreie Block-Splits mit Guard-Gap
│   ├── synthetic_defects.py           # Prozedurale Seilschäden (Ausfransung, Litzenriss, Einschnürung)
│   ├── rope_motion.py                 # Bias-normalisierte virtuelle Seilbewegung via PyTorch grid_sample
│   ├── dvs_simulator.py               # v2e-kompatibler DVS-Simulator (Lin-Log, IIR-Cutoff, Leak, Shot-Noise)
│   ├── event_io.py                    # Einheitliches Event-I/O (.h5, .npz, .csv, .dat, .raw, .aedat4)
│   ├── representations.py             # Equal-Event-Count Spike-Tensoren `(T,2,H,W)`, Voxel-Grids & CEC-Slicing
│   ├── dataset.py                     # PyTorch Dataset & physikalisch konsistente Event-Augmentierung
│   ├── snn_model.py                   # SpikingEventRopeNet (PLIF, ATan, SEW-ADD, TET, SOP/MAC-Schätzung)
│   ├── model.py                       # Klassische Event-CNN-Baseline (EventRopeNet)
│   ├── metrics.py                     # Schwellwertkalibrierung & Subtyp-Metriken
│   ├── generate_dataset.py            # Parallele Datensatzgenerierung & Anti-Shortcut-Report
│   ├── train_pretrain.py              # Pretraining (`--arch snn` Standard oder `--arch cnn`)
│   ├── train_finetune.py              # 2-Phasen Fine-Tuning (Freeze -> Discriminative LR) & K-Fold CV
│   ├── evaluate.py                    # Evaluierung, Sparsity/SOPs, CPU-Latenz, Grad-CAM & SNN-Diagnostik
│   └── infer_stream.py                # Sliding Constant-Event-Count (CEC) Stream-Inferenz
└── tests/
    ├── test_pipeline.py               # Unit-, Physik- & SNN-Surrogate-Tests
    └── test_blender_sim.py            # EVK3-IMX636-Optik-, 6-Klassen-, HDR-Event- & .dat-Tests
```

---

## Setup & Installation

Getestet mit Python 3.14 (`numpy`, `scipy`, `pillow`, `torch`, `scikit-learn`, `h5py`, `matplotlib`, `pyyaml`, `tqdm`). Für `opencv-python`, `torchvision` oder externe SNN-Pakete besteht keine Abhängigkeit.

```powershell
cd C:\Users\jehop\.gemini\antigravity\scratch\glider-rope-event-classifier
pip install -r requirements.txt
```

Optionale Pakete für spezifische Kamera-Rohformate:
- **iniVation (`.aedat4`):** `pip install aedat` (alternativ `dv_processing`)
- **Prophesee (`.raw`):** Metavision SDK (`metavision_core`); `.dat` (EVT Binary CD) wird bereits nativ ohne SDK unterstützt.
- **Offizielle `SensorsINI/v2e`-CLI für eigene Slow-Motion-Videos:**
  ```bash
  git clone https://github.com/SensorsINI/v2e.git
  cd v2e && pip install -e .
  ```
  Die Funktion `run_external_v2e_cli(...)` in `src/dvs_simulator.py` bindet die externe `v2e`-CLI direkt ein.

---

## Verifizierte Ergebnisse (SNN vs. CNN auf Intel i7-1165G7 CPU)

### 1. Anti-Shortcut-Bereinigung der Rohdaten
Im Aalborg-Datensatz (`by9wy6fxsr` v2) sind `Strand Coreout`-Aufnahmen im Rohbild systematisch `34–62 %` dicker und heller als `normal.zip`. Durch Hintergrund-/Helligkeitsnormalisierung und skalennormalisiertes Cropping in `src/rope_motion.py` wurden alle Klassen auf exakt dieselbe scheinbare Seildicke normalisiert:
- `intact` (n=480): `61,6 ± 5,5 px`
- `real_coreout` (n=240): `62,3 ± 5,2 px`
- `synth_glider_wear` (n=240): `60,4 ± 5,8 px`

### 2. Leistungsvergleich auf identischem leckagefreiem Testset (`n = 144`) & Demo-Domain-Shift (`160×120`)

| Metrik | `SpikingEventRopeNet` (SNN, Standard) | `EventRopeNet` (CNN-Baseline) |
| :--- | :---: | :---: |
| **Parameter** | **48.026** | 63.986 |
| **Test ROC-AUC / PR-AUC** | **0,9742 / 0,9748** | 0,9840 / 0,9840 |
| **Test Recall / Specificity** | **0,9722** (`70/72`) / `0,7778` (`th=0,220`) | `0,9444` (`68/72`) / `0,9167` (`th=0,205`) |
| **Echte `Strand Coreout` vs. Intact** | **ROC-AUC = 0,9950 \| Recall = 1,0000** | ROC-AUC = 0,9938 \| Recall = 0,9722 |
| **Prozeduraler Verschleiß vs. Intact** | **ROC-AUC = 0,9533 \| Recall = 0,9444** | ROC-AUC = 0,9742 \| Recall = 0,9167 |
| **Neuromorphe Sparsity / SOP-Ratio** | **15,02 % PLIF-Feuerrate \| 5,16M SOPs vs. 26,63M MACs (19,4 %)** | Dicht (`100 %` MACs) |
| **CPU-Latenz (Intel i7-CPU)** | `16,40 ms / Fenster` (`61 Fenster/s`) | `3,70 ms / Fenster` (`270 Fenster/s`) |
| **Domain-Shift Fine-Tuning (`160×120`)** | **Zero-Shot:** `AUC 0,9300`, `Spec 0,50` → **FT:** **`AUC 0,9400`, `Spec 0,80`, `Rec 1,00`, `F1 0,9091`** | Zero-Shot: `AUC 0,9300`, `Spec 0,50` → FT: `AUC 0,9600`, `Spec 0,80`, `Rec 1,00`, `F1 0,9091` |

**OOD-Check auf `extra.zip` (markierte/beschädigte Seile):** `100,0 %` (SNN bei `th=0,220`) bzw. `93,3 %` (CNN bei `th=0,205`) wurden als auffällig eingestuft. Wichtig für den Flugplatzbetrieb: Dunkle Markierungen, Schlamm oder Grasanhaftungen sollten beim Fine-Tuning gezielt als **Intact Hard-Negatives** aufgenommen werden, damit Schmutzflecken keine Fehlalarme auslösen.

---

## Pipeline & Skripte ausführen

> [!NOTE]
> Eine **vollständige Referenz aller Skripte, CLI-Parameter und Workflows** befindet sich in **[`docs/SCRIPTS_GUIDE.md`](docs/SCRIPTS_GUIDE.md)**.

### Desktop Control Center GUI (`start_gui.bat` / `gui.py`)

Alle Kamera-, Recorder-, Player-, Export-, Trainings-, Evaluations- und Blender-Simulationsskripte lassen sich bequem über eine gemeinsame dunkle Desktop-Oberfläche steuern (wählt automatisch `py3venv` für Kamera/Player bzw. `.venv` für PyTorch/ML):
- **Per Doppelklick:** [`start_gui.bat`](start_gui.bat)
- **Per Terminal:**
  ```powershell
  & "C:\tmp\prophesee\py3venv\Scripts\python.exe" gui.py
  # oder im Projekt-.venv:
  python gui.py
  ```

### 0. Dual-Kamera Live-Feed & Synchronisierte Aufnahme: `metavision_viewer` + RGB (`scripts/show_imx636_feed.py` & `scripts/play_recording.py`)
Startet standardmäßig das **native C++-Programm `metavision_viewer.exe`** für die **Prophesee IMX636 Event-Kamera** (`1280×720`, extrem flüssig & kompakt im `.raw`-Format mit `~2 Bytes/Event`) sowie **parallel die USB-RGB-Kamera** (`UGREEN Camera`):
- **Event-Stream:** `<name>.raw` (Standard über `metavision_viewer`), optional mit `--also-h5` zusätzlich als kompaktes `.h5` (bzw. direkt im `--backend python` als `.h5`, `.dat`, `.npz`, `.csv`)
- **RGB-Stream:** `<name>_rgb.mp4` + `<name>_rgb_timestamps.csv` + `<name>_sync.json`

Die Pfade zur lokalen OpenEB-Kompilierung (inkl. Windows-Umlaut-Workaround) werden automatisch gesetzt.

- **Tastatursteuerung:**
  - `LEERTASTE` im `CD Events`-Fenster (`metavision_viewer`): **Parallele Aufnahme beider Kameras (`.raw` + `_rgb.mp4`) starten / stoppen**
  - `Q` / `ESC` im `CD Events`-Fenster: Beenden (laufende Aufnahme wird sauber gespeichert)
  - `H` / `E` im RGB-Vorschaufenster (oder `--no-rgb-preview`): RGB-Vorschau ausblenden (Aufnahme läuft im Hintergrund weiter)
  - Im Python-Backend (`--backend python`): `E` = Vollbild Event ↔ Dual, `V` = `DUAL` → `EVENT` → `RGB`, `R` / `LEERTASTE` = Aufnahme

> [!TIP]
> Im `metavision_viewer`-Modus läuft die Event-Kamera nativ in C++ (`~2 Bytes/Event`), ohne den Stream durch Python zu belasten. Mit `--also-h5` wird nach dem Stoppen automatisch zusätzlich eine kompakte `compact`+`gzip`-`.h5`-Datei (`~3,7 Bytes/Event`) erzeugt.

```powershell
# 1. Angeschlossene RGB-Kameras prüfen
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --list-rgb-cameras

# 2. Dual-Live-Feed mit nativem metavision_viewer + USB-RGB-Kamera (LEERTASTE im 'CD Events' startet/stoppt Aufnahme)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py

# 3. Nach Stopp zusätzlich automatisch kompaktes .h5 erzeugen (optional ohne separates RGB-Vorschaufenster)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --also-h5 --no-rgb-preview

# 4. Alternativ: Python Side-by-Side Backend (--backend python) inkl. --low-storage Preset
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --backend python --low-storage

# 5. Aufgenommene Datei (.raw oder .h5) synchronisiert mit RGB nebeneinander abspielen (Taste 'E'/'V' wechselt Ansicht)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py -i data/recordings/seil_aufnahme_01.raw --speed 0.25

# 6. Aufgenommene .h5/.dat/.raw-Datei als GIF- oder MP4-Video exportieren
python scripts/preview_events_video.py --input data/recordings/seil_aufnahme_01.h5 --out outputs/seil_aufnahme_01.gif
```

### 1. Unit-, Physik-, Blender- & SNN-Tests
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Mendeley-Daten prüfen & synthetischen Datensatz generieren
```powershell
python -m src.data_acquisition --skip-download
python -m src.generate_dataset
```

### 3. Blender 4.x Prophesee EVK3 (IMX636) 3D-Simulation (`blender_sim/`)
Erzeugt physikalisch kalibrierte 3D-Tageslicht-Wiesen-Aufnahmen mit **fahrendem Zugfahrzeug (`~30 km/h`, 6-DoF-Wiesenfederung, Motorvibration, Seil-Surge & Wiesen-Optical-Flow)** sowie **4 prozeduralen Seilarten** (`dyneema_braid_12`, `kernmantle_sheathed`, `twisted_3strand`, `steel_wire_6strand`) als Linear-OpenEXR HDR ohne Motion Blur via `BLENDER_EEVEE_NEXT`, inkl. 3D→2D-Ground-Truth-Bounding-Boxes (`*_gt.json`), `.h5`, Prophesee `.dat` und visuellen Previews (`evk3_blender_preview.png`, `evk3_cable_types_preview.png`, `evk3_moving_vehicle_preview.gif`):

```powershell
# 12-Clip-Showcase (alle 6 Klassen x alle 4 Kabelarten, fahrendes Zugfahrzeug, train/val/test)
python -m blender_sim.run_batch --prototype --render-scale 25 --num-frames 6 --taa-samples 2

# Gezielt eine Kabelart oder statische Montage erzwingen
python -m blender_sim.run_batch --num-clips 40 --cable-type steel_wire_6strand --mounting-mode vehicle_active

# Vollständiger EVK3-Datensatz (z. B. 2.400 Clips mit strikten Train/Val/Test-Seed-Splits)
python -m blender_sim.run_batch --num-clips 2400

# Direktes SNN-Pretraining auf dem Blender-EVK3-Manifest
python -m src.train_pretrain --arch snn --manifest data/blender_evk3_events/manifest.csv
```

### 4. Training & Modellvergleich (Klassische Event-NNs & SNN)
Neben dem neuromorphen `SpikingEventRopeNet` (`--arch snn`) unterstützt die gesamte Pipeline (`train_pretrain`, `train_finetune`, `evaluate`, `infer_stream`) alle in der Event-Kamera-Praxis gängigen klassischen Architekturen auf denselben `.h5`/`.dat`-Datensätzen:

- `--arch cnn` (**`EventRopeNet`**): Leichtgewichtiges Depthwise-Separable Residual + SE 2D-CNN (Voxel-Grid / Event-Frame / Time-Surface)
- `--arch resnet` (**`EventResNet`**): Klassisches ResNet-2D-Event-CNN (Standard-Baseline aus EST / Prophesee-Benchmarks)
- `--arch convgru` (**`RecurrentEventNet`**): 2D-CNN-Encoder + **ConvGRU** zeitliches Gedächtnis auf `(T, 2, H, W)` Event-Slices (Prophesee RED / E2VID-Paradigma)
- `--arch vit` (**`EventViTNet`**): Hybrider **Event Vision Transformer** (Conv-Stem + Multi-Head Self-Attention, RVT-inspiriert)
- `--arch snn` (**`SpikingEventRopeNet`**): Neuromorphes PLIF-Spiking-Neural-Network

```powershell
# Einzelnes Modell trainieren (optional mit --rep-mode voxel_plus_hist | voxel_grid | event_frame | time_surface)
python -m src.train_pretrain --arch convgru --manifest data/blender_evk3_events/manifest.csv
python -m src.train_pretrain --arch vit --rep-mode time_surface --manifest data/blender_evk3_events/manifest.csv

# Alle klassischen Event-NNs + SNN direkt auf demselben Datensatz vergleichen
python -m src.benchmark_models --manifest data/blender_evk3_events/manifest.csv --archs cnn resnet convgru vit snn
```

### 5. Evaluierung (inkl. Sparsity, SOPs, Spiking Grad-CAM & Spike-Diagnostik) & Stream-Inferenz
```powershell
python scripts/create_dummy_real_dataset.py
python -m src.train_finetune --pretrained outputs/checkpoints/snn_pretrained_best.pt --data-dir data/real_events_demo --out outputs/checkpoints/snn_finetuned_demo_best.pt
python -m src.evaluate --checkpoint outputs/checkpoints/snn_pretrained_best.pt --manifest data/synthetic_events/manifest.csv --split test --include-extra-ood
python -m src.infer_stream --checkpoint outputs/checkpoints/snn_finetuned_demo_best.pt --input data/real_events_demo/continuous_winch_pass.h5 --gt data/real_events_demo/continuous_winch_pass_gt.json --window-events 60000 --stride-events 30000
```

---

## Praxisleitfaden: Eigene echte Event-Daten aufnehmen & SNN Fine-Tunen

### Aufnahme am Seilprüfstand oder an der Winde
1. **Flackerfreie Beleuchtung:** Keine normalen 50/100-Hz-LEDs oder Leuchtstoffröhren verwenden (erzeugen flächendeckende Stör-Events). Nutzt Tageslicht oder geregelte Gleichstrom-(DC-)LED-Strahler.
2. **Kontrastreicher, ruhiger Hintergrund:** Montiert hinter der Seilführung eine mattschwarze Platte (bei hellen/gelben/blauen Kunststoffseilen). Das hält die Event-Rate niedrig und erhält die hohe Sparsity des SNNs.
3. **Spleiße & Schmutz als `intact` aufnehmen:** Nehmt neben sauberem Seil unbedingt intakte Spleiße und leicht verschmutzte Abschnitte unter `intact/` auf.
4. **Halbautomatisches Labeling:** Klebt am Prüfstand in festem Abstand vor/hinter präparierten Schadstellen ein kontraststarkes Markierungsband, um aus längeren Durchläufen automatisch gelabelte Fenster auszuschneiden.
5. **Geschwindigkeitsinvarianz (CEC):** Wählt `window_events` bei `infer_stream.py` passend zur Event-Dichte pro Seilpassage (~15–25 Sensorpixel Verschiebung pro Fenster; im rauscharmen Labor bei `128×96` z. B. `8.000–30.000` Events, bei verrauschten Außenaufnahmen entsprechend höher).

### Datenablage & Fine-Tuning starten
```text
data/real_events/
├── intact/
│   ├── clean_001.h5
│   └── splice_ok_002.aedat4
└── damaged/
    ├── frayed_001.h5
    └── cut_strand_002.dat
```
```powershell
python -m src.train_finetune --pretrained outputs/checkpoints/snn_pretrained_best.pt --data-dir data/real_events --kfold 5
python -m src.infer_stream --checkpoint outputs/checkpoints/snn_finetuned_best.pt --input path/to/winch_recording.h5
```
