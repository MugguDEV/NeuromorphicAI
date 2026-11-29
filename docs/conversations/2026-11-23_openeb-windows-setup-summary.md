# Konversations-Zusammenfassung: OpenEB 5.2.0 Windows-Setup & Übernahme nach `MugguDEV/NeuromorphicAI`

- **Datum:** 2026-11-23 bis 2026-11-29
- **Ursprüngliches Arbeitsverzeichnis:** `D:\Ohm\Fächer\NeuromorpheAI\Projekt\openeb`
- **Ziel-Repository:** `MugguDEV/NeuromorphicAI` (`https://github.com/MugguDEV/NeuromorphicAI.git`)
- **OpenEB-Version:** `5.2.0` (Commit `9003b54`, inkl. Submodul `hdf5_ecf` `b982d908`)

---

## 1. Ausgangslage & Benutzerentscheidungen

1. **Systemprüfung:**
   - Windows 10 Home 64-Bit (NTFS auf `C:` und `D:`, `LongPathsEnabled = 1`)
   - Intel Iris Xe GPU (kein NVIDIA/CUDA → **PyTorch CPU**)
   - Vorhanden: Git `2.55.0`, 7-Zip, Python `3.10.11` (zusätzlich Python `3.14.7` im User-`PATH`), MinGW unter `C:\msys64\mingw64\bin` im Machine-`PATH`
2. **Festgelegte Setup-Optionen:**
   - Alle Nicht-Admin-Schritte vorbereiten, Admin-Schritte (VS 2022 Build Tools & EVK-Treiber) durch den Benutzer ausführen lassen.
   - **Option 1**: Nutzung direkt aus dem `build`-Ordner via `setup_env.bat` (kein systemweites Deployment nach `C:\Program Files\Prophesee`).
   - Vollständiger OpenEB-Build inkl. Python-3.10-Bindings (`PYBIND11_PYTHON_VERSIONS=3.10`) & CPU-PyTorch sowie Prophesee-EVK-Kamera-Treiber (`wdi-simple.exe`), **ohne** Test-Suite (`-DBUILD_TESTING=OFF`).

---

## 2. Durchgeführte Schritte & Installationen

1. **Submodul & Entwicklungstools:**
   - Git-Submodul `sdk/modules/stream/cpp/3rdparty/hdf5_ecf` initialisiert.
   - Portables **CMake `3.26.6`** nach `C:\tools\cmake-3.26.6-windows-x86_64` und **ffmpeg `9.1`** nach `C:\tools\ffmpeg` entpackt und zum User-`PATH` hinzugefügt.
   - **vcpkg `2024.11.16`** nach `C:\vcpkg` entpackt, gebootstrapt (`bootstrap-vcpkg.bat`), aktualisiert (`vcpkg update`) und `utils\windows\11\vcpkg-openeb.json` als `C:\vcpkg\vcpkg.json` übernommen.
   - Python-3.10-venv unter `C:\tmp\prophesee\py3venv` mit `--system-site-packages` erstellt und `requirements_openeb.txt` sowie `requirements_pytorch_cpu.txt` installiert (`numpy 1.26.4`, `opencv-python 4.5.5.64`, `torch 2.9.1+cpu`, `torchvision 0.24.1+cpu`, `pytorch-lightning 2.6.0`).
2. **Visual Studio 2022 Build Tools & EVK-Treiber (Admin):**
   - `vs_buildtools.exe` (`17.14.37906.3`, MSVC `14.44.35207` x64, Windows SDK `10.0.26100.0`, English Language Pack `1033`) in erhöhter PowerShell installiert.
   - `wdi-simple.exe` manuell über den Browser von Prophesee kDrive nach `C:\Users\jehop\Downloads\wdi-simple.exe` geladen und für die drei Prophesee-PIDs (`0x00f4`, `0x00f5`, `0x00f3`, Vendor `0x04b4`) ausgeführt.
3. **vcpkg-Abhängigkeiten & OpenEB Release-Build:**
   - Alle 189 Pakete inkl. Boost `1.84.0`, OpenCV `4.8.0`, HDF5 `1.14.2`, Protobuf `3.21.12`, GLEW, GLFW3, GTest, libusb, dirent und pybind11 `2.11.1` unter `C:\vcpkg\installed\x64-windows` gebaut.
   - OpenEB mit CMake konfiguriert (`base;core;stream;core_ml;ui`) und im `Release`-Modus (`--parallel 4`) kompiliert.

---

## 3. Aufgetretene Probleme & Lösungen

| Problem | Ursache | Lösung |
|---|---|---|
| `wdi-simple.exe` Download via Browser-Subagent blockiert | Agent-Browser blockiert `.exe`-Downloads (`DOWNLOAD_BLOCKED`) | Datei vom Benutzer im eigenen Browser nach `Downloads` geladen |
| `Start-Process -Verb RunAs` schlug fehl | UAC-Elevation wird in der Agent-Umgebung nicht unterstützt (`ERROR_NOT_SUPPORTED`) | Admin-Befehle für VS Build Tools & `wdi-simple.exe` vom Benutzer in Admin-PowerShell ausgeführt |
| `vcpkg install` brach bei `zlib` (101/189) mit HTTP 404 ab | Veraltete 2024-MSYS2-URLs (`msys2-runtime-3.5.4-2`) in `C:\vcpkg\scripts\cmake\vcpkg_acquire_msys.cmake` | Nur `macro(z_vcpkg_acquire_msys_declare_all_packages)` aus aktuellem `microsoft/vcpkg` `master` übernommen (Backup: `.bak`); `vcpkg.json`-Baseline blieb gepinnt |
| PowerShell teilte `-DPYBIND11_PYTHON_VERSIONS=3.10` in `3` und `.10` | Unquotierte `-D`-Argumente mit Punkten werden in PowerShell gesplittet | Alle `-D...`-Parameter in Anführungszeichen übergeben (`"-DPYBIND11_PYTHON_VERSIONS=3.10"`) |
| `protoc.exe` scheiterte in `metavision_device_serialization_obj.vcxproj` | Protobuf `3.21.12` scheitert auf Windows am Umlaut `ä` in `D:\Ohm\Fächer\...` (`Fõcher`) | `protoc.exe`-Aufrufe in der generierten `.vcxproj` auf relative ASCII-Pfade gepatcht (und für das Repo künftig einen Pfad ohne Umlaute empfohlen) |

---

## 4. Finale Verifikation

- `setup_env.bat` in `cmd.exe` (Codepage 850): `MV_HAL_PLUGIN_PATH` und `HDF5_PLUGIN_PATH` existieren und werden korrekt aufgelöst.
- `metavision_viewer.exe --help`, `metavision_software_info.exe` (`Version: 5.2.0`) und `metavision_platform_info.exe`: Exit-Code `0`.
- Python `3.10.11` (`py3venv`, `PYTHONNOUSERSITE=1`): Import von `metavision_hal`, `metavision_sdk_base`, `metavision_sdk_core`, `metavision_sdk_stream`, `metavision_sdk_ui`, `metavision_core`, `metavision_core_ml` sowie `metavision_hal.DeviceDiscovery.list()` erfolgreich (`Exit-Code 0`).

---

## 5. Übernahme in `MugguDEV/NeuromorphicAI`

- Bestehender Build unter `D:\Ohm\Fächer\NeuromorpheAI\Projekt\openeb` blieb unverändert erhalten.
- Im Repository (`D:\tmpRepo`):
  - `openeb/` als Git-Submodul auf Tag `5.2.0` eingebunden (inkl. `hdf5_ecf`), `build/` per `.gitignore` ausgeschlossen.
  - Setup-Anleitung unter `docs/openeb_windows_setup.md` und diese Konversation (`summary` + bereinigtes `transcript.jsonl`) unter `docs/conversations/` hinzugefügt.
