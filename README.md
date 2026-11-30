# NeuromorphicAI

Projekt-Repository für das Fach **Neuromorphe AI**.

## Struktur

- [`glider-rope-event-classifier/`](glider-rope-event-classifier/README.md) – End-to-End Event-Kamera- & SNN-Klassifikationspipeline (`SpikingEventRopeNet`) für Segelflug-Startseile inkl. **Desktop Control Center GUI** ([`start_gui.bat`](glider-rope-event-classifier/start_gui.bat) / [`gui.py`](glider-rope-event-classifier/gui.py)), **Prophesee IMX636 Live-Viewer & Multi-Format-Recorder** ([`show_imx636_feed.py`](glider-rope-event-classifier/scripts/show_imx636_feed.py)) sowie **Blender 4.x/5.x Prophesee EVK3 (IMX636) 3D-Simulator** (`glider-rope-event-classifier/blender_sim/`)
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

## Schnellstart: Desktop Control Center GUI & Dual-Kamera Live-Feed

**Option A – Grafische Oberfläche (empfohlen):** Doppelklick auf [`glider-rope-event-classifier/start_gui.bat`](glider-rope-event-classifier/start_gui.bat) oder per CLI:
```powershell
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/gui.py
```

**Option B – Direkt per CLI:**
```powershell
# 0. Angeschlossene RGB-Kameras prüfen
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py --list-rgb-cameras

# 1. Dual-Aufnahme mit nativem metavision_viewer + USB-RGB-Kamera
#    (LEERTASTE im 'CD Events'-Fenster startet/stoppt parallele .raw + _rgb.mp4 Aufnahme; --also-h5 exportiert zusätzlich .h5)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py --also-h5 --no-rgb-preview

# 2. Alternativ: Python-Backend (--backend python) oder Speicherspar-Modus (--low-storage)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py --backend python --low-storage

# 3. Nur Event-Kamera (ohne RGB-Kamera) direkt 10 Sekunden aufnehmen und danach beenden
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/show_imx636_feed.py `
  --rgb-camera none --record glider-rope-event-classifier/data/recordings/clip_01.h5 --duration 10 --exit-after-record

# 4. Aufgenommene Datei synchronisiert (Event + RGB) abspielen (ohne -i wird automatisch die neueste Aufnahme geöffnet)
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/play_recording.py
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" glider-rope-event-classifier/scripts/play_recording.py `
  -i glider-rope-event-classifier/data/recordings/clip_01.h5 --speed 0.5 --palette coolwarm
```

Alle weiteren Skripte sind detailliert im **[Handbuch aller Skripte (`SCRIPTS_GUIDE.md`)](glider-rope-event-classifier/docs/SCRIPTS_GUIDE.md)** dokumentiert.
