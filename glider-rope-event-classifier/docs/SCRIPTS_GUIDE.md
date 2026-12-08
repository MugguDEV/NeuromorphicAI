# Ausführliches Handbuch aller Skripte & CLI-Module (`glider-rope-event-classifier`)

Dieses Dokument beschreibt **alle ausführbaren Skripte und CLI-Module** im Repository `NeuromorphicAI` (`glider-rope-event-classifier/`), ihre Parameter, Eingabe-/Ausgabeformate sowie typische Befehlszeilen-Workflows von der Live-Aufnahme mit der **Prophesee EVK3 (IMX636)** bis hin zum **Training, Benchmarking und der Echtzeit-Stream-Inferenz**.

---

## Inhaltsverzeichnis

1. [Umgebung & Python-Interpreter](#1-umgebung--python-interpreter)
2. [Hilfs- & Kamera-Skripte (`scripts/` & `viewer.py`)](#2-hilfs---kamera-skripte-scripts--viewerpy)
   - [`scripts/control_ui.py` (`gui.py` / `start_gui.bat`) – Desktop Control Center GUI für alle Programme](#20-scriptscontrol_uipy-guipy--start_guibat--desktop-control-center-gui)
   - [`scripts/show_imx636_feed.py` (bzw. `viewer.py`) – Live-Kamera-Feed & Multi-Format-Recorder](#21-scriptsshow_imx636_feedpy-bzw-viewerpy--live-kamera-feed--multi-format-recorder)
   - [`scripts/play_recording.py` – Interaktiver Event-Player für Aufnahmen (`.h5`, `.dat`, `.raw`, `.npz`, `.csv`)](#22-scriptsplay_recordingpy--interaktiver-event-player-für-aufnahmen-h5-dat-raw-npz-csv)
   - [`scripts/preview_events_video.py` – GIF-/MP4-Video-Renderer für Event-Dateien](#23-scriptspreview_events_videopy--gif-mp4-video-renderer-für-event-dateien)
   - [`scripts/export_event_stream_demo.py` – Storyboard-, 3D-Event-Wolken- & SNN-Demo-Generator](#24-scriptsexport_event_stream_demopy--storyboard--3d-event-wolken---snn-demo-generator)
   - [`scripts/create_dummy_real_dataset.py` – Generator für Domain-Shift-Testset & 1,1-s-Windenstream](#25-scriptscreate_dummy_real_datasetpy--generator-für-domain-shift-testset--11-s-windenstream)
3. [Kern-Pipeline (`src/`)](#3-kern-pipeline-src)
   - [`src/data_acquisition.py` – Mendeley-Datensatz-Download & leckagefreie Block-Splits](#31-srcdata_acquisitionpy--mendeley-datensatz-download--leckagefreie-block-splits)
   - [`src/generate_dataset.py` – Synthetische v2e-Event-Datensatzgenerierung](#32-srcgenerate_datasetpy--synthetische-v2e-event-datensatzgenerierung)
   - [`src/train_pretrain.py` – Pretraining (SNN, CNN, ResNet, ConvGRU, EventViT)](#33-srctrain_pretrainpy--pretraining-snn-cnn-resnet-convgru-eventvit)
   - [`src/train_finetune.py` – Zweiphasiges Domain-Adaptation Fine-Tuning & K-Fold-CV](#34-srctrain_finetunepy--zweiphasiges-domain-adaptation-fine-tuning--k-fold-cv)
   - [`src/benchmark_models.py` – Multi-Architektur-Benchmark (SNN vs. klassische Event-NNs)](#35-srcbenchmark_modelspy--multi-architektur-benchmark-snn-vs-klassische-event-nns)
   - [`src/evaluate.py` – Test-Evaluierung, SOP/Sparsity-Analyse, Spiking Grad-CAM & OOD-Test](#36-srcevaluatepy--test-evaluierung-sopsparsity-analyse-spiking-grad-cam--ood-test)
   - [`src/infer_stream.py` – Kontinuierliche Constant-Event-Count (CEC) Stream-Inferenz](#37-srcinfer_streampy--kontinuierliche-constant-event-count-cec-stream-inferenz)
4. [Blender 4.x / 5.x Prophesee EVK3 (IMX636) 3D-Simulator (`blender_sim/`)](#4-blender-4x--5x-prophesee-evk3-imx636-3d-simulator-blender_sim)
   - [`blender_sim/run_batch.py` – Batch-Orchestrierung für 3D-Seil- & Zugfahrzeug-Simulation](#41-blender_simrun_batchpy--batch-orchestrierung-für-3d-seil---zugfahrzeug-simulation)
   - [`blender_sim/render_clip.py` – Headless Blender OpenEXR-Renderer + 3D→2D Ground-Truth](#42-blender_simrender_clippy--headless-blender-openexr-renderer--3d2d-ground-truth)
   - [`blender_sim/exr_to_prophesee.py` – HDR-EXR zu IMX636 Events (`.h5` & `.dat`) Konverter](#43-blender_simexr_to_propheseepy--hdr-exr-zu-imx636-events-h5--dat-konverter)
5. [Unterstützte Event-Dateiformate (`src/event_io.py`)](#5-unterstützte-event-dateiformate-srcevent_iopy)

---

## 1. Umgebung & Python-Interpreter

Für das Projekt stehen zwei Umgebungen zur Verfügung:

1. **OpenEB / Metavision Python 3.10 Venv (`C:\tmp\prophesee\py3venv\Scripts\python.exe`)**  
   Erforderlich für den direkten Hardware-Zugriff auf die **Prophesee IMX636 Kamera** und `.raw`-Dateien über die kompilierte OpenEB-5.2.0-Umgebung (`D:\Ohm\Fächer\NeuromorpheAI\Projekt\openeb`).
2. **Projekt-Venv (`glider-rope-event-classifier/.venv/Scripts/python.exe`)**  
   Kann für sämtliche PyTorch-/SNN-Trainings-, Simulations- und Auswertungsskripte genutzt werden, die auf `.h5`, `.dat`, `.npz` oder `.csv` arbeiten.

> [!TIP]
> Alle nachfolgenden Befehle werden aus dem Ordner `glider-rope-event-classifier/` ausgeführt:
> ```powershell
> cd "D:\Ohm\Fächer\NeuromorpheAI\Projekt\NeuromorphicAI\glider-rope-event-classifier"
> ```

---

## 2. Hilfs- & Kamera-Skripte (`scripts/` & `viewer.py`)

### 2.0 `scripts/control_ui.py` (`gui.py` / `start_gui.bat`) – Desktop Control Center GUI

Grafische Desktop-Oberfläche (Standard-`tkinter`/`ttk`, Dark Theme) zum komfortablen Steuern sämtlicher Programme des Projekts in 4 Tabs plus Live-Konsolenausgabe, Befehls-Vorschau/Kopierfunktion und sauberer Prozess-Beendigung (`Stoppen`-Button / Fenster-Schließen):
1. **Live-Kamera & Aufnahme:** `metavision-viewer` vs. `python`-Backend, RGB-Kamera-Scan (`--list-rgb-cameras`), `--also-h5`, `--no-rgb-preview`, `--low-storage`, ROI, Subsampling, Anti-Flicker, Trail-Filter sowie Direktstart von `metavision_viewer.exe` (Umlaut-sicher über relative Pfade).
2. **Wiedergabe & Export:** Aufnahme-Browser (`data/recordings/` inkl. Größen- und RGB-Anzeige), Doppelklick-Wiedergabe (`play_recording.py`) und GIF/MP4-Export (`preview_events_video.py`).
3. **KI-Pipeline & Simulation:** Stream-Inferenz (`src.infer_stream`), Pretraining (`src.train_pretrain`), Fine-Tuning (`src.train_finetune`), Evaluierung (`src.evaluate`), Benchmark (`src.benchmark_models`), Blender-3D-Simulation (`blender_sim.run_batch`) und Unit-Tests (`tests/`).
4. **Einstellungen:** Konfigurierbare Interpreter- und OpenEB-Pfade (`py3venv`, `.venv`, `metavision_viewer.exe`, `data/recordings/`) mit Live-Statusprüfung.

```powershell
# Per Doppelklick:
.\start_gui.bat

# Oder über PowerShell:
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" gui.py
```

---

### 2.1 `scripts/show_imx636_feed.py` (bzw. `viewer.py`) – Dual-Kamera Live-Feed & Synchronisierter Recorder (`metavision_viewer` + RGB)

Startet standardmäßig das **native C++-Programm `metavision_viewer.exe`** (`--backend metavision-viewer`) für die angeschlossene **Prophesee Event-Kamera (z. B. EVK3 / EVK4 mit Sony IMX636, 1280×720)** sowie **parallel dazu eine angeschlossene USB-RGB-Kamera** (z. B. `UGREEN Camera`).

Das Event-Kamera-Fenster (`CD Events`) läuft dadurch absolut flüssig auf C++-Niveau und nimmt verlustfrei ins extrem kompakte native **`.raw`-Format (~2 Bytes/Event)** auf. Sobald du im `CD Events`-Fenster die **`LEERTASTE`** drückst, startet bzw. stoppt das Skript automatisch **zeitsynchronisiert auch die parallele USB-RGB-Kamera**:
- **Event-Kamera:** `<name>.raw` (Standard im `metavision-viewer`-Backend) sowie optional per **`--also-h5`** automatischer Export ins kompakte `.h5`-Format nach Aufnahmestopp (ohne den Live-Stream zu bremsen). Im alternativen `--backend python` werden `.h5` sowie optional simultan `.dat`, `.raw`, `.npz` und `.csv` direkt geschrieben.
- **RGB-Kamera:** `<name>_rgb.mp4` (bzw. `.avi` als Fallback) mit automatisch gemessener Real-FPS + `<name>_rgb_timestamps.csv` (exakte `t_rel_us`, `t_wall_ns`, `t_epoch_s` pro Frame).
- **Sync-Metadaten:** `<name>_sync.json` (verknüpft `.raw`/`.h5`, RGB-Video, Frame-Timestamps und Start-Offsets).

- **Automatische RGB-Kamera-Auswahl (`--rgb-camera auto`):** Erkennt angeschlossene DirectShow-/USB-Kameras automatisch und bevorzugt eine externe USB-Kamera (z. B. `UGREEN Camera`) gegenüber einer eingebauten Laptop-Webcam (`720p HD Camera`).
- **Automatische OpenEB-Pfadkonfiguration & Umlaut-Workaround:** Bindet automatisch OpenEB 5.2.0 ein und umgeht das Windows-Umlaut-Problem (z. B. `Fächer`) beim `metavision_viewer.exe`-Aufruf über relatives Staging.
- **Shortcut:** `viewer.py` im Projekt-Hauptverzeichnis ruft direkt `scripts/show_imx636_feed.py` auf.

#### Tastatursteuerung
| Taste / Fenster | Aktion |
| :--- | :--- |
| `LEERTASTE` (im `CD Events`-Fenster) | Startet bzw. stoppt **beide Kameras gleichzeitig** (`.raw` + `_rgb.mp4`). |
| `Maus ziehen` (im `CD Events`-Fenster) | Zieht direkt eine Hardware-**ROI** (Region of Interest) auf dem Sensor auf. |
| `e` / `+` / `-` (im `CD Events`-Fenster) | Hardware-ERC ein/aus bzw. Event-Rate-Limit erhöhen/verringern. |
| `H` oder `E` (im `RGB Preview`-Fenster) | Blendet das separate RGB-Vorschaufenster aus (die parallele RGB-Aufnahme läuft im Hintergrund weiter!). |
| `Q` oder `ESC` (im `CD Events`-Fenster) | Beendet den Recorder (eine laufende Aufnahme wird sauber abgeschlossen). |
| `E` / `V` / `R` (nur im `--backend python`) | Ansicht umschalten (`DUAL` / `EVENT` / `RGB`) bzw. Python-Aufnahme starten/stoppen. |

#### Kommandozeilen-Optionen
| Parameter | Standard | Beschreibung |
| :--- | :--- | :--- |
| `--backend` | `metavision-viewer` | `metavision-viewer` (Standard: natives C++ `metavision_viewer.exe` für flüssige `.raw`-Aufnahme + parallele RGB-Aufnahme) oder `python` (Python `MTWindow` Live-Side-by-Side). |
| `--also-h5` | `False` | Exportiert nach dem Stoppen einer `metavision_viewer`-Aufnahme die `.raw`-Datei zusätzlich automatisch in kompaktes `.h5` (für die SNN-Pipeline). |
| `--no-rgb-preview` | `False` | Blendet im `metavision-viewer`-Modus das separate RGB-Vorschaufenster aus (RGB-Kamera nimmt trotzdem parallel auf). |
| `--roi` | `None` | Hardware-ROI für `metavision_viewer` (`-r X Y W H`). |
| `--subsampling` | `None` | Hardware-Subsampling für `metavision_viewer` (`-d ROW COL`). |
| `--serial` / `--biases` / `--camera-config` | `None` | Kamera-Seriennummer (`-s`), Bias-Datei (`-b`) bzw. JSON-Config (`-j`) für `metavision_viewer`. |
| `-i`, `--input` | `""` (Live-Kamera) | Leer (`""`) für angeschlossene Live-Kameras oder Pfad zu einer `.raw`/`.dat`-Datei. |
| `-o`, `--record` | `None` | Startet die Aufnahme sofort beim Programmstart in diesen Basis-Dateipfad (z. B. `data/recordings/clip01.h5` → erzeugt zusätzlich `clip01_rgb.mp4`, `clip01_rgb_timestamps.csv` und `clip01_sync.json`). |
| `--out-dir` | `data/recordings` | Zielordner für interaktive Aufnahmen per Taste `R` (`imx636_YYYYMMDD_HHMMSS_01.*`). |
| `--formats` | `h5` | Liste der Event-Formate, die gleichzeitig geschrieben werden: `h5`, `dat`, `npz`, `csv`, `raw`. |
| `--duration` | `None` | Optionale Aufnahmedauer in Sekunden (beendet die aktive Aufnahme automatisch nach Ablauf). |
| `--exit-after-record` | `False` | Schließt das Fenster automatisch, sobald die über `--duration` gesetzte Aufnahme beendet ist. |
| `--rgb-camera` | `auto` | Auswahl der parallelen RGB-Kamera: `auto` (bevorzugt externe USB-Kamera), Index (`0`, `1`), Namens-Substring (z. B. `UGREEN`) oder `none` (nur Event-Kamera). |
| `--list-rgb-cameras` | `False` | Listet alle erkannten USB-/DirectShow-RGB-Kameras mit Index auf und beendet das Programm. |
| `--rgb-width` / `--rgb-height` | `1280` / `720` | Gewünschte Auflösung der RGB-Kamera. |
| `--rgb-fps` | `30.0` | Gewünschte Bildrate der RGB-Kamera (Fallback, falls Live-FPS noch nicht gemessen). |
| `--rgb-codec` | `mp4v` | FourCC-Video-Codec für die RGB-Aufnahme (z. B. `mp4v`, `MJPG`). |
| `--rgb-container` | `mp4` | Container-Format für das RGB-Video (`mp4` oder `avi`). |
| `--panel-width` | `640` | Anzeigebreite pro Kamera-Panel in der Dual-Side-by-Side-Ansicht (im Modus `EVENT`/`RGB` wird die volle Fensterbreite genutzt). |
| `--start-view` | `dual` | Start-Ansichtsmodus bei angeschlossener RGB-Kamera (`dual`, `event` oder `rgb`; im Fenster umschaltbar per `E` oder `V`). |
| `--h5-compression` | `gzip` | Asynchrone HDF5-Kompression: `gzip` (Standard, ~3,3× kleiner im Compact-Layout), `lzf` (schneller) oder `none` (unkomprimiert). |
| `--h5-layout` | `compact` | HDF5-Speicherlayout: `compact` (Standard: spaltenweise `uint32/uint16/uint8` + `shuffle`, ~3,7 B/Event statt ~12 B/Event, voll kompatibel mit `load_events_h5`) oder `v2e` (klassisches `(N,4)` `int64`). |
| `--pixel-refractory-us` | `0` (aus) | Software-Refraktärfilter pro Pixel beim Speichern in µs (z. B. `2000` = 2 ms halbiert redundante Pixel-Events). |
| `--spatial-bin` | `1` (aus) | Räumliches Downscaling beim Speichern (`1` = `1280×720`, `2` = `640×360`, `4` = `320×180`). |
| `--low-storage` | `False` | Speicherspar-Preset (aktiviert `compact` + `gzip` + `2000 us` Refraktärfilter + `2 M/s` Hardware-ERC + Anti-Flicker `100 Hz` + Trail-Filter `10000 us` → **~6×–18× kleinere Aufnahmen**). |
| `--max-event-rate` | `-1` (Auto) | Hardware-Event-Rate-Controller (ERC) direkt auf dem IMX636 in Events/s (`-1` = aktiviert bei USB 2.0 automatisch `5.000.000` Events/s gegen `InvalidVectBase`-Paketverluste; `0` = aus). |
| `--antiflicker` | `off` | Hardware-Anti-Flicker-Filter gegen 50/60-Hz-Raumlichtflackern (`100` für Europa, `120` für USA). |
| `--trail-filter-us` | `0` (aus) | Optionaler Hardware-Trail-Filter (`STC_CUT_TRAIL`) in Mikrosekunden (z. B. `10000` gegen Hintergrundrauschen). |
| `--delta-t` | `10000` (10 ms) | Zeitschritt des `EventsIterator` in Mikrosekunden. |
| `--accumulation-time` | `20000` (20 ms) | Integrationszeit pro angezeigtem Event-Bild in Mikrosekunden. |
| `--fps` | `50.0` | Bildwiederholrate der Event-Anzeige. |
| `--palette` | `dark` | Farbpalette: `dark`, `light`, `gray`, `coolwarm`. |

#### Beispiele
```powershell
# 1. Verfügbare RGB-Kameras mit Index auflisten
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --list-rgb-cameras

# 2. Dual-Aufnahme mit nativem metavision_viewer + USB-RGB-Kamera (LEERTASTE im 'CD Events'-Fenster startet/stoppt beide!)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py

# 2b. Zusätzlich nach Aufnahmestopp automatisch als kompaktes .h5 exportieren (und ohne RGB-Vorschaufenster)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --also-h5 --no-rgb-preview

# 2c. Mit Hardware-ROI oder klassischem Python-MTWindow-Backend
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --roi 320 180 640 360
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --backend python

# 3. Gezielt RGB-Kamera wählen & Event-Stream zusätzlich als .dat und Hardware-.raw speichern
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --rgb-camera UGREEN --formats h5 dat raw

# 4. Direkt beim Start 10 Sekunden Dual-Aufnahme starten und danach automatisch beenden
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py `
  --record data/recordings/seil_test_01.h5 --duration 10 --exit-after-record

# 5. Nur Event-Kamera ohne parallele RGB-Kamera
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --rgb-camera none

# 6. Mit Anti-Flicker (50 Hz Raumlicht) & Trail-Filter (weniger Events auf USB 2.0)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --antiflicker 100 --trail-filter-us 10000

# 7. Speicherspar-Modus (~6x-18x kleinere Dateien statt ~1,5 GB für 50 s)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --low-storage

# 8. Alternativ: Extrem kompaktes natives Prophesee .raw (~2 Bytes/Event, direkt über OpenEB Hardware)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --formats raw
```

> [!NOTE]
> **Hinweis zu `[HAL][WARNING] Evt3 protocol violation detected: InvalidVectBase` (USB 2.0):**  
> Wenn die EVK3-IMX636 an einem **USB-2.0-Port (`480 Mbps`)** oder über einen Hub gemeinsam mit der RGB-Kamera betrieben wird, können bei sehr hohen Event-Raten (>5 Mio. Events/s) USB-Pakete verloren gehen. `show_imx636_feed.py` aktiviert bei erkanntem USB 2.0 deshalb automatisch den On-Sensor-Hardware-ERC (`5.0 M Events/s`) und öffnet die Aufnahmedateien vollständig asynchron in den Hintergrund-Threads. Für volle ungedrosselte Bandbreite die IMX636 nach Möglichkeit direkt an einen **USB-3.0-Port** anschließen.

---

### 2.2 `scripts/play_recording.py` – Interaktiver Event- & Dual-Player (`.h5`, `.dat`, `.raw`, `.npz`, `.csv` + RGB)

Spielt aufgenommene oder simulierte Event-Dateien (`.h5`, `.hdf5`, `.dat`, `.raw`, `.npz`, `.csv`, `.aedat4`) in einem interaktiven Player-Fenster mit **Zeitleisten-Slider (Trackbar)**, **Zeitlupe/Zeitraffer**, **Einzelbild-Stepping** und **umschaltbaren Farbpaletten** ab.
- **Automatische synchronisierte Dual-Wiedergabe:** Erkennt automatisch zugehörige RGB-Videos (`*_rgb.mp4` / `*_rgb.avi`), Frame-Timestamps (`*_rgb_timestamps.csv`) sowie Sync-Metadaten (`*_sync.json` bzw. HDF5-Attribute) und zeigt beide Aufnahmen nebeneinander zeitsynchronisiert an.
- **Automatische Dateierkennung:** Wird kein `-i / --input` angegeben, sucht und öffnet das Skript automatisch die **zuletzt aufgenommene Event-Datei** aus `data/recordings/`.

#### Tastatur- & Maussteuerung im Player-Fenster
| Taste / Steuerung | Aktion |
| :--- | :--- |
| `LEERTASTE` | Pause / Weiter |
| `E` | Schaltet direkt zwischen **nur Event-Kamera** (`EVENT`) und **Dual-Ansicht** (`DUAL`) um (sofern RGB-Video vorhanden). |
| `V` | Ansicht umschalten: `DUAL` (nebeneinander) → `EVENT` → `RGB` (sofern ein RGB-Video vorhanden ist). |
| `Pfeil Links` oder `A` | Rückwärts spulen / Einzelbildschritt zurück (pausiert automatisch) |
| `Pfeil Rechts` oder `D` | Vorwärts spulen / Einzelbildschritt vor (pausiert automatisch) |
| `Pfeil Oben` oder `W` | Wiedergabegeschwindigkeit erhöhen (`0.05x` bis `4.0x`) |
| `Pfeil Unten` oder `S` | Wiedergabegeschwindigkeit verringern (Zeitlupe) |
| `+` / `-` | Akkumulationsfenster (Integrationszeit in ms) live vergrößern / verkleinern |
| `C` | Farbpalette live durchschalten (`dark` → `coolwarm` → `gray` → `light`) |
| `L` | Endlosschleife (`Loop`) ein-/ausschalten |
| `H` | Status-HUD oben im Bild ein-/ausblenden |
| `0` oder `R` | Zurück zum Anfang der Aufnahme springen |
| `Timeline-Slider` | Mit der Maus beliebig an jede Stelle der Aufnahme springen |
| `Q` oder `ESC` | Player beenden |

#### Kommandozeilen-Optionen
| Parameter | Standard | Beschreibung |
| :--- | :--- | :--- |
| `-i`, `--input` | Neueste Aufnahme | Pfad zur Event-Datei (`.h5`, `.dat`, `.raw`, `.npz`, `.csv`, `.aedat4`). Ohne Angabe wird automatisch die neueste Datei in `data/recordings/` geladen. |
| `--rgb-video` | Auto-Erkennung | Optionaler expliziter Pfad zu einem Begleit-RGB-Video. |
| `--no-rgb` | `False` | Deaktiviert die automatische Begleit-RGB-Wiedergabe (spielt nur Events ab). |
| `--accumulation-ms` | `20.0` | Integrationszeit pro angezeigtem Frame in Millisekunden. |
| `--fps` | `50.0` | Anzeige-Bildwiederholrate in FPS. |
| `--speed` | `1.0` | Start-Wiedergabegeschwindigkeit (`1.0` = Echtzeit, `0.25` = 4× Zeitlupe). |
| `--palette` | `dark` | Start-Farbpalette: `dark`, `coolwarm`, `gray`, `light`. |
| `--scale` | `0.0` (Auto) | Skalierungsfaktor (bei kleinen Auflösungen wie `128×96` skaliert `0.0` automatisch scharf hoch). |
| `--no-loop` | `False` | Stoppt am Ende der Aufnahme anstatt von vorn zu beginnen. |

#### Beispiele
```powershell
# 1. Automatisch die neueste Aufnahme aus data/recordings/ abspielen (Dual-Ansicht, falls RGB vorhanden)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py

# 2. Eine bestimmte Aufnahme (inkl. zugehörigem *_rgb.mp4) abspielen
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py -i data/recordings/seil_test_01.h5

# 3. In 4-facher Zeitlupe (0.25x) mit 10 ms Akkumulationsfenster und CoolWarm-Palette abspielen
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py `
  -i data/recordings/seil_test_01.h5 --speed 0.25 --accumulation-ms 10 --palette coolwarm
```

---

### 2.3 `scripts/preview_events_video.py` – GIF-/MP4-Video-Renderer für Event-Dateien

Rendert animierte Zeitlupen-Vorschauvideos (`.gif` oder `.mp4`) aus einer einzelnen Event-Datei (`.h5`, `.dat`, `.npz`, `.csv`, `.raw`), einem ganzen Verzeichnis oder einem `manifest.csv` (Grid-Ansicht mit `INTACT` vs. `DAMAGED`).

#### Kommandozeilen-Optionen
| Parameter | Standard | Beschreibung |
| :--- | :--- | :--- |
| `--input` | – | Pfad zu einer einzelnen Event-Datei (z. B. `data/recordings/seil_test_01.h5`). |
| `--manifest` | – | Pfad zu einer `manifest.csv` für eine mehrspaltige Grid-Animation. |
| `--dir` | – | Ordner mit `.h5`-Dateien für eine Grid-Animation. |
| `--out` | `outputs/events_preview.gif` | Ausgabepfad (`.gif` oder `.mp4`). |
| `--num-samples` | `6` | Anzahl der Clips im Grid-Modus (`--manifest` oder `--dir`). |
| `--split` | `None` | Optionaler Split-Filter bei `--manifest` (`train`, `val`, `test`). |
| `--num-frames` | `48` | Anzahl der gerenderten Animationsframes über die Clip-Dauer. |
| `--playback-fps` | `16` | Abspielgeschwindigkeit der GIF/MP4-Datei in FPS. |
| `--scale` | `2` | Ganzzahliger Upscaling-Faktor für scharfe Pixeldarstellung. |
| `--decay` | `0.35` | Nachleuchten (Temporal Trail Decay `0.0 .. 0.95`). |

#### Beispiele
```powershell
# Eine mit show_imx636_feed.py aufgenommene .h5-Datei als GIF/MP4 rendern
python scripts/preview_events_video.py `
  --input data/recordings/seil_test_01.h5 `
  --out outputs/seil_test_01_preview.gif --scale 1 --num-frames 60

# 6er-Grid-Vorschau aus einem generierten Datensatz-Manifest
python scripts/preview_events_video.py `
  --manifest data/synthetic_events/manifest.csv `
  --split test --out outputs/visualizations/test_grid_preview.gif
```

---

### 2.4 `scripts/export_event_stream_demo.py` – Storyboard-, 3D-Event-Wolken- & SNN-Demo-Generator

Wählt drei strikt ungesehene Test-Seilbilder (`Intaktes Dyneema-Seil`, `Echter Core-Out-Schaden`, `Prozeduraler Litzenriss`), führt die virtuelle Kamerafahrt sowie das `v2e`-DVS-Sensormodell aus, klassifiziert die entstehenden Event-Streams mit dem vortrainierten `SpikingEventRopeNet` und exportiert:
- `outputs/demo_streams/demo_intact.h5`, `demo_coreout.h5`, `demo_cut_strand.h5`
- `outputs/demo_streams/event_stream_storyboard.png` (3×4-Storyboard inkl. 3D-`(x, t, y)`-Punktwolke und SNN-Vorhersage)
- `outputs/demo_streams/event_stream_demo.gif` (Side-by-Side-Animation: Graustufen-Kamerafahrt vs. 4,5-ms-Event-Fenster)
- `outputs/demo_streams/viewer_data.json` (kompakte Event-Daten für interaktive Visualisierungen)

```powershell
python scripts/export_event_stream_demo.py
```

---

### 2.5 `scripts/create_dummy_real_dataset.py` – Generator für Domain-Shift-Testset & 1,1-s-Windenstream

Erzeugt ausschließlich aus zurückgehaltenen Test-Bildern (ohne Überschneidung mit Train/Val) ein domänenverschobenes Pseudo-Prüfstands-Dataset unter `data/real_events_demo/`:
- **Geänderte Sensorauflösung:** `160×120` statt `128×96`
- **Outdoor-Domain-Shift:** Erhöhtes Hintergrundrauschen, geänderte Kontrastschwellen, 100-Hz-Beleuchtungsrippel und stärkere Seilvibrationen
- **Einzelclips:** `40` intakte Clips (`data/real_events_demo/intact/`) und `40` beschädigte Clips (`data/real_events_demo/damaged/`) für das Fine-Tuning
- **Kontinuierlicher 1,1-Sekunden-Windenstream:** `data/real_events_demo/continuous_winch_pass.h5` + Ground-Truth-Zeitintervalle `continuous_winch_pass_gt.json` (nahtlos gespiegeltes Seil mit eingebetteter Schadenszone in der Mitte für `src/infer_stream.py`).

```powershell
python scripts/create_dummy_real_dataset.py
```

---

## 3. Kern-Pipeline (`src/`)

### 3.1 `src/data_acquisition.py` – Mendeley-Datensatz-Download & leckagefreie Block-Splits

Lädt die Roharchive des **Aalborg Synthetic Fibre Ropes Dataset** (`by9wy6fxsr`, insbesondere `Strand Coreout.zip` und `rename.docx`) herunter, inspiziert die ZIP-Archive ohne Entpacken auf die Festplatte und teilt jede Seil-Untergruppe in zusammenhängende `train` / `val` / `test`-Blöcke mit `guard_gap`-Pufferframes auf, sodass benachbarte Videoframes niemals zwischen Splits leaken.

```powershell
# Lokale ZIP-Dateien prüfen und Split-Statistik ausgeben (ohne erneuten Download)
python -m src.data_acquisition --skip-download

# Mit benutzerdefinierter YAML-Konfiguration
python -m src.data_acquisition --config configs/default.yaml --skip-download
```

---

### 3.2 `src/generate_dataset.py` – Synthetische v2e-Event-Datensatzgenerierung

Erzeugt aus den leckagefreien Bild-Splits durch skalen- und helligkeitsnormalisierte Seilbewegung (`src/rope_motion.py`), prozedurale Segelflug-Seilschäden (`fray_chafing`, `cut_strand`, `necking_wear` in `src/synthetic_defects.py`) und den physikalischen `v2e`-DVS-Simulator (`src/dvs_simulator.py`) den synthetischen HDF5-Event-Datensatz inkl. `manifest.csv` und `anti_shortcut_report.json`.

```powershell
# Standard-Datensatz (128x96) gemäß configs/default.yaml generieren
python -m src.generate_dataset

# High-FPS-Datensatz (3.000 FPS, 192x144) gemäß configs/high_fps_diverse.yaml generieren
python -m src.generate_dataset --config configs/high_fps_diverse.yaml --workers 6
```

---

### 3.3 `src/train_pretrain.py` – Pretraining (SNN, CNN, ResNet, ConvGRU, EventViT)

Trainiert entweder das neuromorphe **`SpikingEventRopeNet` (`--arch snn`, Standard)** oder eine der vier klassischen Event-Kamera-Architekturen (`cnn`, `resnet`, `convgru`, `vit`) auf einem synthetischen oder in Blender simulierten Event-Datensatz (`manifest.csv`). Kalibriert anschließend automatisch den Entscheidungsschwellwert auf dem Validierungsset für mindestens `95 %` Damage-Recall und wertet auf dem Testset aus.

| Parameter | Standard | Beschreibung |
| :--- | :--- | :--- |
| `--config` | `configs/default.yaml` | Pfad zur YAML-Konfiguration. |
| `--arch` | `snn` | Modellarchitektur: `snn`, `cnn`, `resnet`, `convgru`, `vit`. |
| `--rep-mode` | aus Config | Eingaberepräsentation für klassische 2D-Modelle: `voxel_plus_hist`, `voxel_grid`, `event_frame`, `time_surface`. |
| `--manifest` | aus Config | Optionaler Pfad zu einer `manifest.csv` (z. B. `data/blender_evk3_events/manifest.csv`). |
| `--epochs` | `20` | Anzahl der Trainings-Epochen. |
| `--out` | automatisch | Zielpfad für den besten Checkpoint (`.pt`). |

```powershell
# Neuromorphes SNN trainieren (Standard)
python -m src.train_pretrain --arch snn

# Recurrent ConvGRU oder Event Vision Transformer auf Blender-EVK3-Daten trainieren
python -m src.train_pretrain --arch convgru --manifest data/blender_evk3_events/manifest.csv
python -m src.train_pretrain --arch vit --rep-mode time_surface --manifest data/blender_evk3_events/manifest.csv
```

---

### 3.4 `src/train_finetune.py` – Zweiphasiges Domain-Adaptation Fine-Tuning & K-Fold-CV

Überträgt ein vortrainiertes Modell (`snn_pretrained_best.pt`) auf echte Kameraaufnahmen (Ordnerstruktur `intact/` und `damaged/` mit `.h5`, `.dat`, `.raw`, `.npz`, `.csv` oder `.aedat4`).
- **Phase 1 (Head Warmup):** Backbone eingefroren, nur Klassifikationskopf wird mit `head_lr` angepasst.
- **Phase 2 (Discriminative Fine-Tuning):** Gesamtes Netz wird mit niedriger `backbone_lr` und höherer `head_lr` feinjustiert.
- Unterstützt wahlweise einen festen `70/15/15`-Split oder eine stratifizierte **K-Fold Cross-Validation (`--kfold 5`)**.

```powershell
# Fine-Tuning auf dem domänenverschobenen 160x120 Demo-Datensatz
python -m src.train_finetune `
  --pretrained outputs/checkpoints/snn_pretrained_best.pt `
  --data-dir data/real_events_demo `
  --out outputs/checkpoints/snn_finetuned_demo_best.pt

# Fine-Tuning auf eigenen IMX636-Aufnahmen mit 5-Fold Cross-Validation
python -m src.train_finetune `
  --pretrained outputs/checkpoints/snn_pretrained_best.pt `
  --data-dir data/real_events --kfold 5
```

---

### 3.5 `src/benchmark_models.py` – Multi-Architektur-Benchmark (SNN vs. klassische Event-NNs)

Trainiert und vergleicht alle unterstützten Architekturen (`cnn`, `resnet`, `convgru`, `vit`, `snn`) unter identischen Bedingungen auf demselben `manifest.csv`-Datensatz und erstellt eine Vergleichstabelle sowie `outputs/visualizations/model_benchmark_comparison.json` und `.png` (ROC-AUC, PR-AUC, Recall, Specificity, Parameteranzahl, CPU-Latenz).

```powershell
python -m src.benchmark_models `
  --manifest data/synthetic_events/manifest.csv `
  --archs cnn resnet convgru vit snn --epochs 15
```

---

### 3.6 `src/evaluate.py` – Test-Evaluierung, SOP/Sparsity-Analyse, Spiking Grad-CAM & OOD-Test

Wertet einen gespeicherten Checkpoint umfassend auf einem Test-Split aus:
- Gesamtmetriken (`ROC-AUC`, `PR-AUC`, `F1`, `Recall`, `Specificity`, Confusion Matrix)
- Aufschlüsselung nach Schadens-Subtyp (`coreoutH`, `coreoutSL`, `fray_chafing`, `cut_strand`, `necking_wear`)
- **Neuromorphe Effizienzmetriken (bei SNN):** Mittlere PLIF-Feuerrate pro Schicht, Synaptic Operations (`SOPs`) vs. dichte `MACs` und kumulative Genauigkeit über die SNN-Zeitschritte `t = 1..T`
- **CPU-Inferenzlatenz** (Single-Window Benchmark)
- **Visualisierungen:** `eval_diagnostics.png`, `gradcam_examples.png`, `snn_spike_activity.png`
- **Optionaler Out-of-Distribution-(OOD-)Test (`--include-extra-ood`)** auf `extra.zip`

```powershell
python -m src.evaluate `
  --checkpoint outputs/checkpoints/snn_pretrained_best.pt `
  --manifest data/synthetic_events/manifest.csv `
  --split test --include-extra-ood
```

---

### 3.7 `src/infer_stream.py` – Kontinuierliche Constant-Event-Count (CEC) Stream-Inferenz

Führt eine geschwindigkeitsinvariante **Sliding-Window-Inferenz** über eine kontinuierliche Event-Aufnahme (`.h5`, `.dat`, `.raw`, `.npz`, `.csv`, `.aedat4`) aus. Jedes Fenster enthält exakt `--window-events` Events (Standard: `60000`) mit einem Vorschub von `--stride-events` (Standard: `30000`).
- Gibt alle erkannten Schadens-Zeitintervalle `[start_ms, end_ms]` mit Spitzenwahrscheinlichkeit aus.
- Speichert den Zeitverlauf und ein Event-Spektrogramm als Plot (`outputs/visualizations/stream_inference_timeline.png`) sowie alle Fenster-Vorhersagen als JSON.

```powershell
# Stream-Inferenz auf dem 1,1s Demo-Windenstream mit Ground-Truth-Abgleich
python -m src.infer_stream `
  --checkpoint outputs/checkpoints/snn_finetuned_demo_best.pt `
  --input data/real_events_demo/continuous_winch_pass.h5 `
  --gt data/real_events_demo/continuous_winch_pass_gt.json `
  --window-events 60000 --stride-events 30000

# Stream-Inferenz auf einer eigenen mit show_imx636_feed.py aufgenommenen IMX636-Datei
python -m src.infer_stream `
  --checkpoint outputs/checkpoints/snn_pretrained_best.pt `
  --input data/recordings/seil_test_01.h5 `
  --window-events 80000 --stride-events 40000
```

---

## 4. Blender 4.x / 5.x Prophesee EVK3 (IMX636) 3D-Simulator (`blender_sim/`)

Das Modul `blender_sim/` simuliert einen realistischen Flugplatz-Prüfstand bzw. ein mit `~30 km/h` über eine Wiese fahrendes Seil-Zugfahrzeug mit einer **Prophesee EVK3-HD (Sony IMX636, 1280×720, 4,86 µm Pixel, CS-Mount-Optik)**.

### 4.1 `blender_sim/run_batch.py` – Batch-Orchestrierung für 3D-Seil- & Zugfahrzeug-Simulation

Steuert den gesamten zweistufigen Simulationsprozess:
1. Headless-Rendering von linearen 16-Bit-OpenEXR-HDR-Frames in Blender (`render_clip.py`), standardmäßig zu **100 % fokussiert auf das reale gelbe / UV-ausgeblichene 12-fach geflochtene Dyneema-Hohlgeflecht** (`dyneema_braid_12`, flachgedrückte Rauten-Litzen inkl. dunkler Abriebstreifen & feiner Gebrauchsfussel) über **9 Zustandsklassen**:
   - **Negativ (50 %, Label 0):** `intact` (inkl. starker Verschmutzung, UV-Ausbleichung & harmloser Gebrauchsfussel als Hard-Negatives), `splice_ok` (zulässiger Langspleiß).
   - **Positiv / Beschädigt (50 %, Label 1):** `partial_break` (Fast-Abriss / Sanduhr-Bruchstelle mit zwei aufgepilzten weißen Faserbüscheln & dünnem Reststrang), `kink_bend` (lokaler Knick + einseitig aufgewölbte Litzen-Knubbel), `foreign_twig` (eingeklemmter dunkler Zweig / Astgabel / Halm quer durchs Geflecht), `fray_chafing`, `cut_strand`, `core_out`, `necking_melt`.
   *(Weitere Seilarten wie `kernmantle_sheathed`, `twisted_3strand`, `steel_wire_6strand` oder `mixed_all` bleiben per `--cable-type` wählbar).*
2. Konvertierung der linearen HDR-Irradianz-Frames in asynchrone Prophesee-IMX636-Events (`.h5` & `.dat`) inkl. 3D→2D-Bounding-Box-Ground-Truth (`*_gt.json`), `manifest.csv` und Vorschau-Grafiken.
3. Unterstützt automatisches **Clip- & Frame-Resume**, falls ein langer Batch unterbrochen wurde.

```powershell
# Schneller 14-Clip-Prototyp über alle 9 Dyneema-Klassen
python -m blender_sim.run_batch --prototype --render-scale 25 --num-frames 12 --taa-samples 4

# Vollständigen realistischen Trainingsdatensatz (z. B. 2.400 Clips, 100 % Dyneema 12-Braid) generieren
python -m blender_sim.run_batch --num-clips 2400
```

### 4.2 `blender_sim/render_clip.py` – Headless Blender OpenEXR-Renderer + 3D→2D Ground-Truth

Wird normalerweise automatisch von `run_batch.py` über `blender --background --python blender_sim/render_clip.py -- ...` gestartet, kann aber auch einzeln für einen spezifischen Clip aufgerufen werden, um lineare EXR-Frames und die `clip_meta.json` (inkl. 2D-Schadens-Bounding-Boxen in Sensorpixeln) zu erzeugen.

### 4.3 `blender_sim/exr_to_prophesee.py` – HDR-EXR zu IMX636 Events (`.h5` & `.dat`) Konverter

Konvertiert einen Ordner linearer OpenEXR-Frames über das physikalische IMX636-Pixelmodell (logarithmische Photorezeptor-Antwort, IIR-Tiefpass, asymmetrische ON/OFF-Kontrastschwellen, Pixel-zu-Pixel-Mismatch, Refraktärzeit, Trail-Filter & Event Rate Controller) in `.h5`- und Prophesee-`.dat`-Dateien.

```powershell
python -m blender_sim.exr_to_prophesee `
  --exr-dir data/blender_evk3_events/tmp_exr/clip_0000 `
  --out-h5 data/blender_evk3_events/train/damaged/clip_0000.h5 `
  --out-dat data/blender_evk3_events/train/damaged/clip_0000.dat `
  --cleanup-exr
```

---

## 5. Unterstützte Event-Dateiformate (`src/event_io.py`)

Alle Skripte im Projekt nutzen die zentrale I/O-Schicht `src/event_io.py` (`load_events` / `save_events`):

| Dateiendung | Lesen | Schreiben | Beschreibung |
| :--- | :---: | :---: | :--- |
| **`.h5` / `.hdf5`** | Ja | Ja | Primäres Pipeline- & `v2e`-Format: Dataset `events` der Form `(N, 4)` mit Spalten `[t_us, x, y, p]` (`int64`, `gzip`-komprimiert) + HDF5-Attribute `width`, `height`, `num_events`, `duration_us`. Unterstützt beim Lesen auch strukturierte Prophesee-HDF5-Dateien (`/CD/events`). |
| **`.dat`** | Ja | Ja | Prophesee EVT2 CD Binary Format (pure Python, funktioniert auch ohne installiertes Metavision SDK). |
| **`.raw`** | Ja | Ja (Live) | Natives Prophesee Hardware-RAW-Format (`EVT3` / `EVT21`). Lesen über `metavision_core.event_io.EventsIterator`, Live-Mitschreiben in `show_imx636_feed.py` über `i_events_stream.log_raw_data(...)`. |
| **`.npz`** | Ja | Ja | Komprimiertes NumPy-Archiv mit Arrays `x`, `y`, `t`, `p`, `width`, `height`. |
| **`.csv`** | Ja | Ja | CSV-Textdatei mit Header `x,y,t,p` (erkennt beim Einlesen automatisch auch `t,x,y,p`). |
| **`.aedat4`** | Ja | – | iniVation DV / DAVIS Format (via `aedat` oder `dv_processing`). |
