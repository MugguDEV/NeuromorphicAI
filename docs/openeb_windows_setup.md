# OpenEB 5.2.0 – Windows Setup & Build Guide

Diese Anleitung dokumentiert die vollständig getestete Windows-Installation von **Prophesee OpenEB 5.2.0** für das Projekt **MugguDEV/NeuromorphicAI** (Option 1: Ausführung direkt aus dem `build`-Ordner, ohne Test-Suite `-DBUILD_TESTING=OFF`, mit Python-3.10-Bindings und CPU-PyTorch).

> [!TIP]
> **Vollautomatische 1-Befehl-Installation (auf jedem Windows-10/11-PC):**  
> Statt die Schritte unten manuell auszuführen, reicht nach dem Klonen der Aufruf von [`scripts/setup_openeb_windows.bat`](../scripts/setup_openeb_windows.bat) (oder per PowerShell `powershell -ExecutionPolicy Bypass -File .\scripts\setup_openeb_windows.ps1`, optional `-InstallUsbDrivers`). Das Skript erkennt oder installiert alle Tools automatisch, legt bei Umlauten/Leerzeichen im Pfad selbstständig eine reine ASCII-NTFS-Junction an und erstellt am Ende den fertigen Starter `openeb_shell.cmd`.

> [!IMPORTANT]
> **Manueller Build – kein Umlaut im Pfad:** Beim manuellen Ausführen der CMake-Befehle unten sollte das Repository in einem reinen ASCII-Pfad ohne Umlaute liegen (z. B. `D:\NeuromorphicAI`), da `protoc.exe` 3.21.12 sonst bei Pfaden wie `Fächer` scheitert.

---

## 1. Repository inklusive Submodulen klonen

```powershell
git clone --recurse-submodules https://github.com/MugguDEV/NeuromorphicAI.git
```

Falls bereits ohne `--recurse-submodules` geklont wurde:

```powershell
git submodule update --init --recursive
```

Danach liegt OpenEB auf Tag `5.2.0` unter `openeb/` inkl. `openeb/sdk/modules/stream/cpp/3rdparty/hdf5_ecf`.

---

## 2. Systemvoraussetzungen & Tools

Getestete Konfiguration:
- **OS**: Windows 10/11 64-Bit (`x64`), NTFS-Dateisystem, `LongPathsEnabled = 1`
- **Git**: Git for Windows
- **CMake**: `3.26.6` (z. B. portabel unter `C:\tools\cmake-3.26.6-windows-x86_64\bin` im Benutzer-`PATH`)
- **Compiler**: Visual Studio 2022 Build Tools (`VCTools`-Workload, Windows 10/11 SDK, **English Language Pack `En-us`**)
  ```powershell
  # In einer Administrator-PowerShell:
  Start-Process -FilePath "vs_buildtools.exe" -ArgumentList "--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --addProductLang En-us" -Wait
  ```
- **ffmpeg**: z. B. portabel unter `C:\tools\ffmpeg\bin` im Benutzer-`PATH`
- **Python**: `3.10.11` (64-Bit, inkl. `include\Python.h` und `libs\python310.lib`)
- **vcpkg**: Tag `2024.11.16` unter `C:\vcpkg`

---

## 3. Python-3.10-Umgebung (CPU-PyTorch)

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe" -m venv C:\tmp\prophesee\py3venv --system-site-packages
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" -m pip install --upgrade pip
& "C:\tmp\prophesee\py3venv\Scripts\python.exe" -m pip install `
  -r openeb\utils\python\requirements_openeb.txt `
  -r openeb\utils\python\requirements_pytorch_cpu.txt
```

*(Bei NVIDIA-GPU mit CUDA stattdessen `openeb\utils\python\requirements_pytorch_cuda.txt` verwenden.)*

---

## 4. C++-Abhängigkeiten über `vcpkg` bauen

1. `vcpkg` `2024.11.16` nach `C:\vcpkg` entpacken, bootstrappen und die OpenEB-Manifest-Datei kopieren:
   ```powershell
   Set-Location C:\vcpkg
   cmd /c bootstrap-vcpkg.bat
   .\vcpkg.exe update
   Copy-Item "<REPO_DIR>\openeb\utils\windows\11\vcpkg-openeb.json" "C:\vcpkg\vcpkg.json" -Force
   ```

2. **Bekannter Workaround (veraltete MSYS2-URLs in `vcpkg 2024.11.16`):**  
   In `C:\vcpkg\scripts\cmake\vcpkg_acquire_msys.cmake` verweist `macro(z_vcpkg_acquire_msys_declare_all_packages)` auf ältere 2024-MSYS2-Pakete (z. B. `msys2-runtime-3.5.4-2`), die auf den MSYS2-Mirrors HTTP 404 liefern.  
   **Lösung:** Nur den Block ab `macro(z_vcpkg_acquire_msys_declare_all_packages)` aus dem aktuellen `microsoft/vcpkg`-`master` übernehmen; die Zeilen davor (`1–266`, inkl. `vcpkg_download_distfile`) unverändert beibehalten. Die Paketversionen bleiben über `vcpkg.json` (`baseline: fba75d09065fcc76a25dcf386b1d00d33f5175af`) exakt gepinnt:
   ```powershell
   $target = "C:\vcpkg\scripts\cmake\vcpkg_acquire_msys.cmake"
   if (-not (Test-Path "$target.bak")) { Copy-Item $target "$target.bak" }
   $local = Get-Content -LiteralPath $target -Raw -Encoding UTF8
   $upstream = (Invoke-WebRequest -Uri "https://raw.githubusercontent.com/microsoft/vcpkg/master/scripts/cmake/vcpkg_acquire_msys.cmake" -UseBasicParsing).Content
   $marker = "macro(z_vcpkg_acquire_msys_declare_all_packages)"
   $merged = $local.Substring(0, $local.IndexOf($marker)) + $upstream.Substring($upstream.IndexOf($marker))
   [System.IO.File]::WriteAllText($target, $merged, (New-Object System.Text.UTF8Encoding($false)))
   ```

3. Abhängigkeiten für `x64-windows` bauen (ggf. `msys64` aus dem Session-`PATH` entfernen, damit CMake/vcpkg nicht versehentlich MinGW findet):
   ```powershell
   $env:PATH = ($env:PATH -split ';' | Where-Object { $_ -and ($_ -notmatch 'msys64') }) -join ';'
   Set-Location C:\vcpkg
   .\vcpkg.exe install --triplet x64-windows --x-install-root installed --clean-after-build
   ```

---

## 5. OpenEB konfigurieren und kompilieren (Release)

> [!NOTE]
> In PowerShell müssen `-D...`-Argumente mit Punkten (wie `"-DPYBIND11_PYTHON_VERSIONS=3.10"`) in Anführungszeichen stehen, da PowerShell unquotierte Argumente bei `.` aufteilt.

```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -and ($_ -notmatch 'msys64') }) -join ';'
$env:PATH = "C:\tools\cmake-3.26.6-windows-x86_64\bin;C:\tools\ffmpeg\bin;$env:PATH"

$repoDir = "<REPO_DIR>"
$buildDir = "$repoDir\openeb\build"
New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
Set-Location -LiteralPath $buildDir

cmake .. `
  -G "Visual Studio 17 2022" -A x64 `
  "-DCMAKE_TOOLCHAIN_FILE=$repoDir\openeb\cmake\toolchains\vcpkg.cmake" `
  "-DVCPKG_DIRECTORY=C:\vcpkg" `
  "-DPYBIND11_PYTHON_VERSIONS=3.10" `
  "-DPython3_ROOT_DIR=$env:LOCALAPPDATA\Programs\Python\Python310" `
  "-DPython3_EXECUTABLE=$env:LOCALAPPDATA\Programs\Python\Python310\python.exe" `
  "-DBUILD_TESTING=OFF"

cmake --build . --config Release --parallel 4
```

### Hinweis zu Umlauten in Pfaden (`protoc.exe`)
Falls doch in einem Pfad mit Umlaut (z. B. `D:\Ohm\Fächer\...`) gebaut wird, scheitert `protoc.exe` bei `metavision_device_serialization_obj.vcxproj` mit `No such file or directory`. Abhilfe: Entweder in einen reinen ASCII-Pfad klonen (empfohlen) oder in der generierten `build\sdk\modules\stream\cpp\src\protobuf\metavision_device_serialization_obj.vcxproj` die `protoc.exe`-Aufrufe auf `--cpp_out :.` und relative ASCII-Pfade (`-I ../../../../../../../sdk/modules/stream/cpp/src/protobuf ...`) umstellen.

---

## 6. Prophesee EVK-Kamera-Treiber (Optional, für physische Kameras)

1. `wdi-simple.exe` von Prophesee herunterladen:  
   https://kdrive.infomaniak.com/app/share/975517/cb164518-e68f-49fd-a6a1-eea693783bd2
2. In einer **Administrator-PowerShell** / **Administrator-CMD** ausführen:
   ```powershell
   .\wdi-simple.exe -n "EVK" -m "Prophesee" -v 0x04b4 -p 0x00f4
   .\wdi-simple.exe -n "EVK" -m "Prophesee" -v 0x04b4 -p 0x00f5
   .\wdi-simple.exe -n "EVK" -m "Prophesee" -v 0x04b4 -p 0x00f3
   ```

---

## 7. Nutzung (Option 1: direkt aus dem `build`-Ordner) & Verifikation

In einer Eingabeaufforderung (`cmd.exe`):

```bat
call "<OPENEB_SRC_DIR>\build\utils\scripts\setup_env.bat"
call C:\tmp\prophesee\py3venv\Scripts\activate.bat
set PYTHONNOUSERSITE=1
```

Verifikation:

```bat
metavision_viewer.exe --help
metavision_software_info.exe
metavision_platform_info.exe
python -c "import metavision_hal, metavision_sdk_base, metavision_sdk_core, metavision_sdk_stream, metavision_sdk_ui, metavision_core, metavision_core_ml; print('ALL_METAVISION_IMPORTS_OK')"
```
