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

## 2. Festgelegte Auslegung (Checkliste vor Implementierungsstart von Meilenstein 1)

Folgende Parameter wurden für die Standardkonfiguration (`blender_sim/sim_config.yaml`) festgelegt:

### Frage 1: Kamera-Montage & Kinematik beim `30 km/h`-Autoschlepp
*Für eine Event-Kamera ist die Relativbewegung zwischen Kamera, Seil und grüner Wiese entscheidend:*
- [x] **Option A — Stationär am Boden / an einer Umlenkrolle / Seilführung:** Wiese und Horizont sind statisch, das Seil läuft mit `~30 km/h` (`8,33 m/s`) durch das Bild (höchstes Signal-zu-Rausch-Verhältnis). *(Standard: `mounting_mode: "static"`; Fahrzeug-Modi `vehicle_no_payout`, `vehicle_active`, `mixed` ebenfalls in `camera_rig.py` verfügbar).*
- [ ] **Option B1 — Fest am fahrenden Zugfahrzeug (`30 km/h`) ohne Abspulen:** Das Seil steht relativ zur Kamera weitgehend still (nur Vibrationen/Peitschen), während die grüne Wiese mit `30 km/h` vorbeizieht.
- [ ] **Option B2 — Auf dem fahrenden Zugfahrzeug mit aktiver Seilführung / Winde:** Sowohl Seil als auch Wiese bewegen sich relativ zur Kamera + Fahrzeugvibrationen.
- *Notiz / Gewählte Option:* `Stationär an Boden/Seilführung als Standard (+ Fahrzeugmodi konfigurierbar)`

### Frage 2: Konkretes CS-/C-Mount-Objektiv & Sensor-ROI
- [x] Vorhandene Brennweite `f`: `16 mm / 25 mm` *(optimal für `50–100 cm` Abstand bei `4,86 µm` IMX636 Pixelpitch)*
- [x] Eingestellte / geplante Blende `N`: `f / 2.0 – 2.8` *(scharfes Seil + natürliches Bokeh auf entfernter Wiese)*
- [x] Simulation exakt nach **IMX636-Spezifikation** (`1280×720 px`, `6,2208×3,4992 mm`, `4,86 µm`), mit optionalem Hardware-`I_ROI` (`sensor.roi`) und `--render-scale` für schnelles CPU-Prototyping:
  - [x] Voll-HD (`1280×720`)   [ ] Hardware-ROI: `optional (z. B. 320 × 192 px bei 4,86 µm)`

### Frage 3: Exakte Bauart des Kunststoff-Windenseils
- [x] **12-fach geflochtenes Hohlgeflecht** (z. B. Dyneema SK75/78, Skydyn, Liros D-Pro) *(Standard `braid_12`, `sheathed` optional)*
- [ ] **Ummanteltes Kunststoffseil** (glatte Polymer-/Textilhülle über tragendem Kern)
- [x] Seildurchmesser: `4,5 – 6,5 mm` | Seilfarbe(n): `Gelb, Neon-Orange, Grau, Weiß, Blau, Rot (+ Schmutz/Nässe)`

### Frage 4: Kameraperspektive & Hintergrund
- [x] Blickrichtung nach unten / schräg gegen **grüne Wiese** (`camera_pitch_deg < -8°`)
- [x] Blickrichtung horizontal / gemischt (**Wiese + Horizont + Bäume**, `-8° .. +8°`)
- [x] Blickrichtung nach oben gegen **hellen Himmel / Wolken** (`camera_pitch_deg > +8°`)
- [x] Ist im Realbetrieb eine kleine **mattschwarze Kontrastplatte** direkt hinter dem Seil möglich? [ ] Ja  [x] Nein *(Standard `use_contrast_plate: false`, optional zuschaltbar)*

### Frage 5: Ziel-Ausgabe & Annotations-Tiefe
- [x] **Binäre Klassifikation** (*intakt inkl. sauberer Spleiße* vs. *beschädigt*) – direkt passend zu unserem `SpikingEventRopeNet`
- [x] Zusätzlich **Mehrklassen-Defekttypen** (`intact`, `splice_ok`, `fray_chafing`, `cut_strand`, `core_out`, `necking_melt`)
- [x] Zusätzlich **2D-Bounding-Boxes** pro Mikrosekunden-Frame + `[t_enter_us, t_exit_us]` (`*_gt.json`) sowie Export als **`.h5` und Prophesee `.dat`**

### Frage 6: Verfügbare Render-Hardware für Blender 4.x
- [x] Unterstützt sowohl CPU-Prototyping (`--prototype --render-scale 25`) in Blender 4.2 LTS (`BLENDER_EEVEE_NEXT`) als auch vollauflösendes GPU-Batch-Rendern (`2.400` Clips)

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

Die EXR-Sequenz wird direkt in das physikalische IMX636-Sensormodell (parallel zu [dvs_simulator.py](../src/dvs_simulator.py)) eingespeist:

1. **Direkte lineare Luminanz-zu-Log-Wandlung:**
   - `Y = 0,2126·R + 0,7152·G + 0,0722·B` → `L = ln(Y + ε)` (echtes physikalisches Log-Verhalten über den gesamten HDR-Bereich).
2. **IMX636 Domain Randomization:**
   - Kontrastschwellen `pos_thres` / `neg_thres` (`[0,15, 0,35]`, Pixel-Mismatch `sigma = 0,03–0,05`), Refraktärzeit (`15–150 µs`), intensitätsabhängiger Tiefpass (`bias_fo`), Hintergrund-Shot-Noise (`0,5–8 Hz/px`), Leak-Events (`0,05–0,5 Hz/px`), `~0,01 %` Hot Pixels (`I_DigitalEventMask`) sowie Prophesee Event-Trail-Filter (`I_EventTrailFilterModule`) und Event Rate Controller (`I_ErcModule`).
3. **Nahtloser Export & Speicherhygiene:**
   - Export als komprimiertes **HDF5** (`(t_us, x, y, p)`) und **Prophesee `.dat`** + `manifest.csv` (direkt kompatibel mit [train_pretrain.py](../src/train_pretrain.py) für `SpikingEventRopeNet` und `EventRopeNet`).
   - EXR-Zwischenbilder werden pro Clip sofort nach Event-Konvertierung gelöscht, um Speicherplatz auf der Festplatte gering zu halten.

---

## 8. Phase 5: Modulare Paketstruktur (`blender_sim/`), Datensatzplan & Meilensteine

### Implementierte Paketstruktur
```text
blender_sim/
├── __init__.py             # Paket-Konstanten für alle 6 Seilklassen
├── sim_config.yaml         # EVK3-IMX636-Optik, Kinematik (30 km/h), Licht, IMX636-Biases
├── rope_builder.py         # 12-Strang-Geflecht / ummanteltes Seil + PBR-Anisotropie/Schmutz
├── defect_generator.py     # Prozedurale Defekte (fray_chafing, cut_strand, core_out, necking_melt, splice_ok, intact)
├── meadow_world.py         # Grüne Wiese, 3D-Grasbüschel, Nishita-Sonne, Wolken & Schatten
├── camera_rig.py           # EVK3-CS-Mount-Kamera (6,2208×3,4992 mm), DoF, static vs. vehicle_mounted
├── render_clip.py          # Headless Blender-Worker (`blender --background --python ...`) + 3D→2D GT
├── exr_to_prophesee.py     # Linear-EXR → IMX636 Events (.h5 / .dat) + automatisches EXR-Cleanup
└── run_batch.py            # Batch-Orchestrierung mit strikten Seed-Splits (Train 70% / Val 15% / Test 15%)
```

### Zielgröße des Datensatzes
- **2.000 – 3.000 Clips** mit strikt disjunkten Seil-, Licht- und Wiesen-Seeds:
  - `50 %` negativ (`35 %` intakt sauber/nass/schmutzig + `15 %` zulässige Spleiße `splice_ok`)
  - `50 %` positiv (gleichmäßig auf `fray_chafing`, `cut_strand`, `core_out`, `necking_melt` in den Stufen *leicht / mittel / schwer*).

### Meilensteine & Status
1. **Meilenstein 1 (Abgeschlossen):** Auslegungsparameter festgelegt + Blender 4.2 LTS Headless-Pipeline eingerichtet.
2. **Meilenstein 2 (Abgeschlossen):** Vollständiger Pipeline-Durchlauf (`rope_builder.py` + `meadow_world.py` + `camera_rig.py` + `render_clip.py` + `exr_to_prophesee.py` + `run_batch.py`) implementiert und visuell verifiziert.
3. **Meilenstein 3 (Abgeschlossen):** Alle 6 Klassen, Domain Randomization (Nishita-Sonne, Wiese, Vibration, Schmutz, IMX636-Biases, Trail/ERC), `.h5`- & `.dat`-Export sowie 3D→2D-Ground-Truth-Export inkl. Unit-Tests (`tests/test_blender_sim.py`) umgesetzt.
4. **Meilenstein 3b (Abgeschlossen — Fahrendes Zugfahrzeug & 4 Seilarten):**
   - **6-DoF-Fahrzeugkinematik (`mounting_mode: vehicle_moving`):** `vehicle_active` (Zugfahrzeug `25–38 km/h` + aktiver Seilauszug `14–32 km/h`) und `vehicle_no_payout` (Zugfahrzeug `25–38 km/h` + elastischer Tow-Hitch-Surge + Wiesenfederung/Motorvibration + bewegter Wiesen-Optical-Flow).
   - **4 prozedurale 3D-Seilarten (`mixed_all`):** `dyneema_braid_12` (12-Strang UHMWPE), `kernmantle_sheathed` (Mantel + Kontrastkern + Spiral-Kennfaden), `twisted_3strand` (3-Strang PP gedreht) und `steel_wire_6strand` (metallisches 6-litziges Stahlseil inkl. Fleischhaken & Korbbildung).
   - **Automatische Preview-Ausgaben:** 6-Klassen-Grid (`evk3_blender_preview.png`), 4-Seilarten-Grid (`evk3_cable_types_preview.png`) und animiertes Zeitverlaufs-GIF (`evk3_moving_vehicle_preview.gif`).
5. **Meilenstein 4 (Sim-to-Real-Kalibrierung mit echter EVK3-Hardware):**
   - Eine kurze **10-s-Außenaufnahme** mit dem echten **Prophesee EVK3** über grüner Wiese bei `~30 km/h` erstellen.
   - Seildicke in Pixeln sowie Event-Raten auf Seil vs. Wiese zwischen 10 Blender-Clips und 10 echten EVK3-Ausschnitten abgleichen (`bias_diff`, DoF-Blende, Gras-Kontrast in `sim_config.yaml` nachjustieren).
   - Danach `2.400` Clips im Batch rendern (`python -m blender_sim.run_batch --num-clips 2400`), **Pretraining** von `SpikingEventRopeNet` starten (`python -m src.train_pretrain --arch snn --manifest data/blender_evk3_events/manifest.csv`) und per **2-Phasen-Fine-Tuning** auf echte EVK3-Daten adaptieren (`src/train_finetune.py`).
