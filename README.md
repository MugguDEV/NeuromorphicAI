# NeuromorphicAI

Projekt-Repository für das Fach **Neuromorphe AI**.

## Struktur

- [`glider-rope-event-classifier/`](glider-rope-event-classifier/README.md) – End-to-End Event-Kamera- & SNN-Klassifikationspipeline (`SpikingEventRopeNet`) für Segelflug-Startseile inkl. **Blender 4.x Prophesee EVK3 (IMX636) 3D-Simulator** (`glider-rope-event-classifier/blender_sim/`)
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
