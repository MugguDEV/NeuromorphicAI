# Umsetzungsplan: Blender-Simulation für Prophesee EVK3 (IMX636) – Segelflug-Kunststoffseile im Tageslicht-Autoschlepp

Dieses Dokument beschreibt den detaillierten technischen Umsetzungsplan zur Erzeugung synthetischer, physikalisch realistischer Event-Kamera-Trainingsdaten in **Blender 4.x** für ein **Spiking Neural Network (SNN)** bzw. **Deep Neural Network (DNN)** zur Erkennung von Seilschäden an Kunststoff-Startseilen.

---

## 1. Zielsetzung & Hardware-Spezifikation

### Kamera: Prophesee Evaluation Kit v3 (`EVK3 - IMX636 720P-CD-CS-MOUNT`)
Alle optischen und sensorischen Parameter der Blender-Simulation werden exakt auf dieses Kit abgestimmt:

| Parameter | Spezifikation | Relevanz für die Simulation |
| :--- | :--- | :--- |
| **Sensor** | Sony **IMX636** (`720P-CD`, Contrast Detection) | Asynchrone Pixel-Events `(x, y, t_µs, p)` auf logarithmische Helligkeitsänderungen |
| **Optisches Format** | `1/2.5"` (Diagonale ca. `7,1 mm`) | Bestimmt die Sensorgröße in Blenders virtueller Kamera |
| **Aktive Sensorfläche** | `6,22 mm × 3,50 mm` (`1280 × 720 px × 4,86 µm`) | Exakte Eingabe für `cam.data.sensor_width = 6.22` |
| **Auflösung** | HD `1280 × 720 px` (`720P`) | Unterstützt Voll-HD sowie enge Hardware-ROIs (z. B. `320×192`) |
| **Pixelpitch** | `4,86 µm × 4,86 µm` | Maßgeblich für räumliche Abtastung und Beugung/Schärfentiefe |
| **Objektivanschluss** | **CS-Mount** *(C-Mount-Objektive mit 5-mm-Adapterring nutzbar)* | Bestimmt verfügbare Standardbrennweiten (`8–35 mm`) |
| **Dynamikbereich** | **`> 120 dB` HDR** | Erfordert zwingend **linearen HDR-Render-Output (OpenEXR)** statt 8-Bit sRGB |
| **Wichtige Sensor-Biases & Filter** | `bias_diff_on`, `bias_diff_off`, `bias_fo` (Tiefpass), `bias_refr` (Refraktärzeit), Anti-Flicker / Event-Trail / ERC | Werden im EXR-zu-Event-Konverter über Domain Randomization nachgebildet |
| **Exportformate (Metavision SDK)** | `.raw` → `.dat` / `.csv` / `.hdf5` | Kompatibel mit unserem bestehenden `src/event_io.py` |

### Einsatzszenario in der realen Anwendung
- **Kameraabstand zum Seil:** `50 cm – 100 cm` (`0,50 m – 1,00 m`)
- **Umgebung & Licht:** Start auf **grüner Wiese** bei Tag (**ausschließlich natürliches Sonnenlicht** / Bewölkung)
- **Zugbetrieb:** Zugfahrzeug mit ausreichend PS zieht das Segelflugzeug am Kunststoff-Startseil mit ca. **`30 km/h` (`8,33 m/s`)** nach oben.

---

## 2. Offene Fragen (Checkliste vor Implementierungsstart von Meilenstein 1)

Bitte diese 6 Punkte vorab festlegen und hier ankreuzen bzw. eintragen, damit Geometrie, Kinematik und Optik in Blender exakt zu eurem realen Aufbau passen:

### Frage 1: Kamera-Montage & Kinematik beim `30 km/h`-Autoschlepp
*Für eine Event-Kamera ist die Relativbewegung zwischen Kamera, Seil und grüner Wiese entscheidend:*
- [ ] **Option A — Stationär am Boden / an einer Umlenkrolle / Seilführung:** Wiese und Horizont sind statisch, das Seil läuft mit `~30 km/h` (`8,33 m/s`) durch das Bild (höchstes Signal-zu-Rausch-Verhältnis).
- [ ] **Option B1 — Fest am fahrenden Zugfahrzeug (`30 km/h`) ohne Abspulen:** Das Seil steht relativ zur Kamera weitgehend still (nur Vibrationen/Peitschen), während die grüne Wiese mit `30 km/h` vorbeizieht.
- [ ] **Option B2 — Auf dem fahrenden Zugfahrzeug mit aktiver Seilführung / Winde:** Sowohl Seil als auch Wiese bewegen sich relativ zur Kamera + Fahrzeugvibrationen.
- *Notiz / Gewählte Option:* `__________________________________________________`

### Frage 2: Konkretes CS-/C-Mount-Objektiv & Sensor-ROI
- [ ] Vorhandene Brennweite `f`: `_____ mm` *(z. B. `16 mm`, `25 mm` oder CS-Mount-Kit-Objektiv)*
- [ ] Eingestellte / geplante Blende `N`: `f / _____` *(z. B. `f/2.0`, `f/2.8`, `f/4.0`)*
- [ ] Simulation in **Voll-HD (`1280×720`)** oder direkt als **Hardware-ROI** (z. B. `320×192` / `640×240` für höhere USB-Bandbreite & schnelleres Training)?
  - [ ] Voll-HD (`1280×720`)   [ ] Hardware-ROI: `_____ × _____ px`

### Frage 3: Exakte Bauart des Kunststoff-Windenseils
- [ ] **12-fach geflochtenes Hohlgeflecht** (z. B. Dyneema SK75/78, Skydyn, Liros D-Pro)
- [ ] **Ummanteltes Kunststoffseil** (glatte Polymer-/Textilhülle über tragendem Kern)
- [ ] Seildurchmesser: `_____ mm` *(typisch `4,5 – 6,5 mm`)* | Seilfarbe(n): `____________________`

### Frage 4: Kameraperspektive & Hintergrund
- [ ] Blickrichtung nach unten / schräg gegen **grüne Wiese**
- [ ] Blickrichtung horizontal / gemischt (**Wiese + Horizont + Bäume**)
- [ ] Blickrichtung nach oben gegen **hellen Himmel / Wolken**
- [ ] Ist im Realbetrieb eine kleine **mattschwarze Kontrastplatte** direkt hinter dem Seil möglich? [ ] Ja  [ ] Nein

### Frage 5: Ziel-Ausgabe & Annotations-Tiefe
- [ ] **Binäre Klassifikation** (*intakt inkl. sauberer Spleiße* vs. *beschädigt*) – direkt passend zu unserem `SpikingEventRopeNet`
- [ ] Zusätzlich **Mehrklassen-Defekttypen** (`fray_chafing`, `cut_strand`, `core_out`, `necking_melt`)
- [ ] Zusätzlich **2D-Bounding-Boxes / Pixelmasken** pro Zeitfenster für Objektdetektoren (z. B. Spiking-YOLO)

### Frage 6: Verfügbare Render-Hardware für Blender 4.x
- [ ] Dedizierte NVIDIA-/AMD-GPU vorhanden (Modell: `__________________`) → Batch-Rendern von `2.000+` Clips gut machbar
- [ ] Nur CPU / Laptop (`i7-1165G7`, Iris Xe) → zuerst kompakter Prototyp / kleine Kalibrierserie (`50–200` Clips) oder Auslagerung auf Uni-/Cloud-GPU

---

## 3. Phase 0: Optik-, Auflösungs-, Kinematik- & Abtast-Auslegung

### 3.1 Optik-Berechnung für IMX636 (`6,22 mm × 3,50 mm`, `1280 × 720 px`) bei `50 – 100 cm` Abstand
Für ein typisches Kunststoff-Startseil mit Durchmesser `d = 5 mm` ergeben sich je nach CS-/C-Mount-Objektiv folgende Abbildungsmaßstäbe:

| Brennweite `f` | Abstand `D` | Sichtfeld (`FOV_x × FOV_y`) | Auflösung [mm/px] | `5 mm`-Seil in Pixeln | Eignung für Faserdefekte |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `8 mm` | `100 cm` | `778 × 438 mm` | `0,61 mm/px` | `~8 px` | **Zu gering** (abstehende Mikrofasern kaum auflösbar) |
| `8 mm` | `50 cm` | `389 × 219 mm` | `0,30 mm/px` | `~16 px` | Akzeptabel für grobe Kerben/Core-Outs |
| **`16 mm`** | **`50–75 cm`** | **`194–292 × 109–164 mm`** | **`0,15–0,23 mm/px`** | **`22–33 px`** | **Optimal** für `50–75 cm` Abstand |
| **`25 mm`** | **`75–100 cm`** | **`187–249 × 105–140 mm`** | **`0,15–0,19 mm/px`** | **`26–33 px`** | **Optimal** für `75–100 cm` Abstand |
| `35 mm` | `100 cm` | `178 × 100 mm` | `0,14 mm/px` | `~36 px` | Sehr detailreich, aber enges Sichtfeld bei starkem Flattern |

- **Schärfentiefe & Bokeh (Offenblende `f/2.0 – f/2.8`):** Fokuspunkt exakt auf dem Seil (`D = 0,50–1,00 m`). Dadurch werden einzelne abstehende `0,2 mm`-Fasern messerscharf auf `1–2 px` abgebildet, während die entfernte grüne Wiese (bei `2–6 m` dahinter) im Bokeh weichgezeichnet wird und wesentlich weniger störende Hintergrund-Events erzeugt.

### 3.2 Sub-Pixel-Abtastung (Virtuelle Framerate vs. Renderzeit)
Für aliasingfreie, saubere Event-Erzeugung darf sich eine Kontrastkante zwischen zwei gerenderten OpenEXR-Frames maximal **`0,5 – 1,0 px`** bewegen:
- Bei `v = 30 km/h = 8,33 m/s` und `0,20 mm/px` wandert das Seil mit `~41.650 px/s`.
- Für `≤ 0,8 px/Frame` ist eine virtuelle Abtastrate von **`~25.000 – 45.000 FPS`** (`Δt ≈ 22 – 40 µs` pro Frame) nötig.
- **Effizienz-Trick:** Ein Schaden durchquert ein `20 cm` breites Sichtfeld bei `30 km/h` in nur `~24 ms`. Pro Trainingsclip genügt deshalb ein **`15 – 35 ms`-Durchlauffester**, also ca. **`250 – 450` gerenderte Frames pro Clip** statt sekundenlanger Videos.

---

## 4. Phase 1: Prozedurales 3D-Kunststoffseil & Defekt-Generator (`bpy` + Geometry Nodes)

Da Event-Kameras primär auf reale 3D-Silhouetten- und Schattenkanten reagieren, wird das Seil als echte hochaufgelöste 3D-Fasergeometrie aufgebaut (`rope_builder.py`, `defect_generator.py`):

1. **12-Strang-Hohlgeflecht (`bmesh` / Geometry Nodes):**
   - 6 rechtsgängige + 6 linksgängige sinusförmig verwobene Helix-Litzen entlang einer leicht gekrümmten/schwingenden Bahnkurve (`Länge ≈ 1,8 m`, `Ø 4,5 – 6,5 mm`).
   - Feine Längsrillen auf jeder Litze (anisotrope Normal-Map für realistische Filament-Glanzlichter).
   - *Optional für ummantelte Seile:* Glatte äußere Hülle über Kerngeflecht mit separater Riss-/Abrieb-Maske.
2. **Realistischer Kunststoff-PBR-Shader:**
   - `Principled BSDF` mit synthetischem Faserglanz (`Roughness 0,30–0,55`, `Anisotropic 0,60–0,85`, leichter `Coat`).
   - **Domain Randomization:** Seilfarben (Gelb, Orange, Hellgrau, Weiß, Blau, Rot), UV-Ausbleichung, feuchte/dunkle Abschnitte sowie lokale **Gras- und Erdschmutz-Flecken** als `intact`-Hard-Negatives.
3. **6 prozedurale Klassen:**
   - **`intact`:** Unbeschädigtes Geflecht (sauber, feucht, leicht gras-/erdverschmutzt).
   - **`splice_ok` *(kritisches Hard Negative)*:** Zulässiger Langspleiß mit glatter, konischer Verdickung (`+20–35 %` Durchmesser, keine abstehenden Faserenden) — verhindert Fehlalarme an intakten Spleißen.
   - **`fray_chafing` *(Faserpelz / Scheuerstelle)*:** 30–120 feine gekrümmte Haar-/Kurven-Fasern (`Ø 0,15–0,6 mm`, Länge `3–25 mm`), leicht im `30 km/h`-Fahrtwind nach hinten gebogen, kombiniert mit lokaler Oberflächen-Aufrauung.
   - **`cut_strand` *(Litzenanriss / -bruch)*:** 1–3 durchtrennte Einzel-Litzen stehen ab, deutliche Einkerbung in der Seilsilhouette + aufgefächerte Faserenden.
   - **`core_out` *(Kernbruch / Schlaufe)*:** Herausquellende Faserschlaufe (analog zu den Aalborg-Aufnahmen).
   - **`necking_melt` *(Einschnürung / thermischer Verschleiß)*:** Lokale Durchmesser-Verjüngung (`-15 %` bis `-35 %` über `2–6 cm`) mit glatter, stark reflektierender geschmolzener Kunststoffzone (`Roughness 0,08–0,18`).

---

## 5. Phase 2: Flugplatz-Szene, Natürliches Sonnenlicht & Dynamik (`meadow_world.py`, `camera_rig.py`)

1. **Natürliches Sonnenlicht & Himmel:**
   - Blenders physikalische **Nishita Sky Texture**: Sonnenhöhe `12°–65°`, Azimut `0°–360°` (Front-, Seiten- und Gegenlicht), wechselnd zwischen klarem Himmel und diffuser Bewölkung (Outdoor-HDRIs).
   - Zufällige vorbeiziehende Fahrzeug- oder Wolkenschatten zur Robustheit gegen Helligkeitssprünge.
2. **Grüne Wiese & Flugplatz-Horizont:**
   - `50 m × 50 m`-Wiesengelände mit mehrskaligem Gras-/Klee-/Erde-Shader + **Geometry-Nodes-Grashalme/Büschel** (inkl. leichter Windbewegung), ferner Baum-/Hangar-Horizont.
   - Randomisierte Kamera-Neigung (`-25°` Wiese, `0°` Horizont, `+25°` Himmel/Wolken) und Seil-Steigwinkel (`5°–45°` Richtung Segelflugzeug).
3. **Dynamik:**
   - Längsgeschwindigkeit `v ∈ [20, 50] km/h` (Schwerpunkt `30 km/h`), überlagerte Querschwingung/Flattern (`10–80 Hz`, `2–25 mm`), leichter Drall (`±180°/s`).
   - Im `vehicle_mounted`-Modus: zusätzliche 6-DoF-Fahrzeug-Erschütterungen durch unebene Grasnarbe (`2–15 Hz`) + Motorvibration (`25–80 Hz`).

---

## 6. Phase 3: Zwingende Blender-Render-Regeln für Event-Kameras (`render_clip.py`)

Damit der Simulator keine künstlichen Render-Artefakte als Events missdeutet, müssen folgende Einstellungen exakt eingehalten werden:

1. **Linearer HDR-Output (OpenEXR, 16-bit Half-Float):**
   - `scene.view_settings.view_transform = 'Raw'` (kein `AgX`/`Filmic`, kein Gamma-Clipping), sodass der `>120 dB`-Kontrastumfang des IMX636 zwischen direktem Sonnenreflex auf weißem Dyneema und Schatten korrekt erhalten bleibt.
2. **Kein Motion Blur (`scene.render.use_motion_blur = False`):**
   - Bewegungsunschärfe verschmiert Kontrastkanten und zerstört zeitlich präzise Event-Trigger.
3. **Render-Engine `EEVEE Next` statt verrauschtem `Cycles`:**
   - Monte-Carlo-Rauschen und besonders Einzelbild-Denoiser (OIDN) in Cycles erzeugen Bild-zu-Bild-Flimmern → führt zu Millionen falscher Hintergrund-Events!
   - **EEVEE Next** (Blender 4.x, mit Raytraced Shadows & Depth-of-Field) ist **100 % deterministisch**, flimmerfrei und deutlich schneller.
4. **Vollautomatisches Ground-Truth-Labeling aus 3D:**
   - Über `bpy_extras.object_utils.world_to_camera_view` werden zu jedem Mikrosekunden-Frame automatisch `[t_enter_us, t_exit_us]`, der Clip-Status (*intakt/beschädigt*), der Defekt-Subtyp sowie optional 2D-Bounding-Boxes und Object-Index-Masken exportiert.

---

## 7. Phase 4: Konvertierung Linear-EXR → Prophesee EVK3/IMX636 Events (`exr_to_prophesee.py`)

Die EXR-Sequenz wird direkt in das physikalische IMX636-Sensormodell (Erweiterung unseres bestehenden [dvs_simulator.py](file:///C:/Users/jehop/.gemini/antigravity/scratch/glider-rope-event-classifier/src/dvs_simulator.py)) eingespeist:

1. **Direkte lineare Luminanz-zu-Log-Wandlung:**
   - `Y = 0,2126·R + 0,7152·G + 0,0722·B` → `L = ln(Y + ε)` (echtes physikalisches Log-Verhalten über den gesamten HDR-Bereich).
2. **IMX636 Domain Randomization:**
   - Kontrastschwellen `pos_thres` / `neg_thres` (`[0,15, 0,35]`, Pixel-Mismatch `sigma = 0,03–0,05`), Refraktärzeit (`10–150 µs`), intensitätsabhängiger Tiefpass (`bias_fo`), Hintergrund-Shot-Noise (`0,5–8 Hz/px`), Leak-Events (`0,05–0,5 Hz/px`) und `~0,01 %` Hot Pixels.
3. **Nahtloser Export & Speicherhygiene:**
   - Export als komprimiertes **HDF5** (`(t_us, x, y, p)`) und optional **Prophesee `.dat`** + `manifest.csv` (direkt kompatibel mit [train_pretrain.py](file:///C:/Users/jehop/.gemini/antigravity/scratch/glider-rope-event-classifier/src/train_pretrain.py) für `SpikingEventRopeNet` und `EventRopeNet`).
   - EXR-Zwischenbilder werden pro Clip sofort nach Event-Konvertierung gelöscht, um Speicherplatz auf der Festplatte gering zu halten.

---

## 8. Phase 5: Modulare Paketstruktur (`blender_sim/`), Datensatzplan & Meilensteine

### Geplante Erweiterung im Projekt
```text
blender_sim/
├── sim_config.yaml         # EVK3-IMX636-Optik, Kinematik (30 km/h), Licht, IMX636-Biases
├── rope_builder.py         # 12-Strang-Geflecht / ummanteltes Seil + PBR-Anisotropie/Schmutz
├── defect_generator.py     # Prozedurale Defekte (fray_chafing, cut_strand, core_out, necking_melt, splice_ok)
├── meadow_world.py         # Grüne Wiese, Geometry-Nodes-Gras, Nishita-Sonne & Outdoor-HDRIs
├── camera_rig.py           # EVK3-CS-Mount-Kamera (6,22×3,50 mm), DoF, static vs. vehicle_mounted
├── render_clip.py          # Headless Blender-Worker (`blender --background --python ...`) + 3D→2D GT
├── exr_to_prophesee.py     # Linear-EXR → IMX636 Events (.h5 / .dat) + automatisches EXR-Cleanup
└── run_batch.py            # Batch-Orchestrierung mit strikten Seed-Splits (Train 70% / Val 15% / Test 15%)
```

### Zielgröße des Datensatzes
- **2.000 – 3.000 Clips** mit strikt disjunkten Seil-, Licht- und Wiesen-Seeds:
  - `50 %` negativ (`35 %` intakt sauber/nass/schmutzig + `15 %` zulässige Spleiße `splice_ok`)
  - `50 %` positiv (gleichmäßig auf `fray_chafing`, `cut_strand`, `core_out`, `necking_melt` in den Stufen *leicht / mittel / schwer*).

### Meilensteine
1. **Meilenstein 1:** Offene Fragen (Abschnitt 2) festlegen + Blender 4.x-Umgebung einrichten.
2. **Meilenstein 2:** Minimal-Prototyp (`rope_builder.py` + `meadow_world.py` + `camera_rig.py` + `render_clip.py` + `exr_to_prophesee.py`) mit 5 Testclips (`intact` vs. `cut_strand` / `fray_chafing`) rendern und visuell prüfen.
3. **Meilenstein 3:** Alle 6 Klassen, Domain Randomization (Sonne, Wiese, Vibration, Schmutz) und 3D→2D-Ground-Truth-Export vervollständigen.
4. **Meilenstein 4 (Sim-to-Real-Kalibrierung):**
   - Eine kurze **10-s-Außenaufnahme** mit dem echten **Prophesee EVK3** über grüner Wiese bei `~30 km/h` erstellen.
   - Seildicke in Pixeln sowie Event-Raten auf Seil vs. Wiese zwischen 10 Blender-Clips und 10 echten EVK3-Ausschnitten abgleichen (`bias_diff`, DoF-Blende, Gras-Kontrast nachjustieren).
   - Danach `2.000+` Clips im Batch rendern, **Pretraining** von `SpikingEventRopeNet` starten (`src/train_pretrain.py`) und per **2-Phasen-Fine-Tuning** auf echte EVK3-Daten adaptieren (`src/train_finetune.py`).
