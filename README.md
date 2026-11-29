# NeuromorphicAI

Projekt-Repository für das Fach **Neuromorphe AI**.

## Struktur

- [`glider-rope-event-classifier/`](glider-rope-event-classifier/README.md) – End-to-End Event-Kamera- & SNN-Klassifikationspipeline (`SpikingEventRopeNet`) für Segelflug-Startseile inkl. **Blender 4.x Prophesee EVK3 (IMX636) 3D-Simulator** (`glider-rope-event-classifier/blender_sim/`)
- `openeb/` – [Prophesee OpenEB](https://github.com/prophesee-ai/openeb) als Git-Submodul (Tag `5.2.0`, inkl. `hdf5_ecf`)
- [docs/openeb_windows_setup.md](docs/openeb_windows_setup.md) – Vollständige Windows-Build- und Setup-Anleitung (CMake, Visual Studio 2022 Build Tools, `vcpkg`, Python-3.10-Bindings, EVK-Treiber & Workarounds)
- [docs/conversations/2026-11-23_openeb-windows-setup-summary.md](docs/conversations/2026-11-23_openeb-windows-setup-summary.md) – Zusammenfassung der Setup-Konversation
- [docs/conversations/2026-11-23_openeb-windows-setup-transcript.jsonl](docs/conversations/2026-11-23_openeb-windows-setup-transcript.jsonl) – Bereinigtes Konversationstranskript

## Klonen

```bash
git clone --recurse-submodules https://github.com/MugguDEV/NeuromorphicAI.git
```

> [!NOTE]
> Unter Windows empfiehlt sich ein Pfad ohne Umlaute (siehe [Windows Setup Guide](docs/openeb_windows_setup.md)).
