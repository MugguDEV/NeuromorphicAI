# NeuromorphicAI

Projekt-Repository für das Fach **Neuromorphe AI**.

## Struktur

- [`glider-rope-event-classifier/`](glider-rope-event-classifier/README.md) – End-to-End Event-Kamera- & SNN-Klassifikationspipeline (`SpikingEventRopeNet`) für Segelflug-Startseile inkl. **Prophesee IMX636 Live-Viewer & Multi-Format-Recorder** ([`show_imx636_feed.py`](glider-rope-event-classifier/scripts/show_imx636_feed.py)) sowie **Blender 4.x/5.x Prophesee EVK3 (IMX636) 3D-Simulator** (`glider-rope-event-classifier/blender_sim/`)
- [`glider-rope-event-classifier/docs/SCRIPTS_GUIDE.md`](glider-rope-event-classifier/docs/SCRIPTS_GUIDE.md) – **Ausführliches Handbuch zu allen Skripten & CLI-Modulen** (Live-Kamera-Feed & `.h5`/`.dat`/`.raw`/`.npz`/`.csv`-Aufnahme, Video-Preview-Export, Datensatzgenerierung, SNN/CNN/ResNet/ConvGRU/ViT-Training, Evaluierung & Stream-Inferenz)
- [`scripts/setup_openeb_windows.ps1`](scripts/setup_openeb_windows.ps1) / [`scripts/setup_openeb_windows.bat`](scripts/setup_openeb_windows.bat) – Universelles 1-Klick-Installations- und Build-Skript für OpenEB 5.2.0 auf Windows 10/11
- `openeb/` – [Prophesee OpenEB](https://github.com/prophesee-ai/openeb) als Git-Submodul (Tag `5.2.0`, inkl. `hdf5_ecf`)
- [docs/openeb_windows_setup.md](docs/openeb_windows_setup.md) – Vollständige Windows-Build- und Setup-Anleitung (CMake, Visual Studio 2022 Build Tools, `vcpkg`, Python-3.10-Bindings, EVK-Treiber & Workarounds)
- [docs/conversations/2026-11-23_openeb-windows-setup-summary.md](docs/conversations/2026-11-23_openeb-windows-setup-summary.md) – Zusammenfassung der Setup-Konversation
- [docs/conversations/2026-11-23_openeb-windows-setup-transcript.jsonl](docs/conversations/2026-11-23_openeb-windows-setup-transcript.jsonl) – Bereinigtes Konversationstranskript

## Klonen & OpenEB Schnellstart (Windows 10/11)

```powershell
git clone --recurse-submodules https://github.com/MugguDEV/NeuromorphicAI.git
cd NeuromorphicAI
.\scripts\setup_openeb_windows.bat
```

Das Skript [`scripts/setup_openeb_windows.ps1`](scripts/setup_openeb_windows.ps1) (bzw. per Doppelklick `scripts\setup_openeb_windows.bat`) läuft auf jedem Windows-10/11-PC vollautomatisch durch: initialisiert fehlende Submodule, umgeht Umlaute/Leerzeichen im Pfad automatisch per NTFS-Junction, lädt bei Bedarf Python 3.10.11, CMake, FFmpeg, Visual Studio Build Tools & `vcpkg` nach, kompiliert OpenEB 5.2.0 (`Release`) und legt im Repo-Root einen fertigen Starter **`openeb_shell.cmd`** an. Details siehe [Windows Setup Guide](docs/openeb_windows_setup.md).

## Schnellstart: Prophesee IMX636 Live-Feed & Aufnahme (`.h5`, `.dat`, `.raw`, `.npz`, `.csv`)

```powershell
# 1. Live-Feed anzeigen (im Kamerafenster Taste 'R' oder LEERTASTE drücken, um .h5-Aufnahme zu starten/stoppen)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py

# 2. Gleichzeitig in mehreren Formaten aufnehmen (.h5, .dat, .raw)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py --formats h5 dat raw

# 3. Direkt beim Start 10 Sekunden lang aufnehmen und danach beenden
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py `
  --record glider-rope-event-classifier/data/recordings/clip_01.h5 --duration 10 --exit-after-record

# 4. Aufgenommene Datei interaktiv abspielen (ohne -i wird automatisch die neueste Aufnahme aus data/recordings/ geöffnet)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/play_recording.py
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/play_recording.py `
  -i glider-rope-event-classifier/data/recordings/clip_01.h5 --speed 0.5 --palette coolwarm
```

Alle weiteren Skripte sind detailliert im **[Handbuch aller Skripte (`SCRIPTS_GUIDE.md`)](glider-rope-event-classifier/docs/SCRIPTS_GUIDE.md)** dokumentiert.
