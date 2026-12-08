# CableDetector – Seilschäden mit SpikingJelly erkennen

**Stand: Architekturentwurf.** Ein Spiking Convolutional Neural Network (SCNN) soll alle 2 ms anhand der letzten 12 ms entscheiden, ob am vorbeilaufenden Seil ein Schaden sichtbar ist. Die erste Version klassifiziert das gesamte Zeitfenster. Sie liefert weder eine Position im Bild noch eine Schadensart.

Zuerst wird das Netz mit Blender-Simulationen trainiert und validiert. Danach folgen die Prüfung mit realen IMX636-Aufnahmen und der Livebetrieb an der feststehenden Kamera. Erkennungsleistung, Latenz und Chipkompatibilität sind noch offen.

## Datengrundlage

Das [Blender-Manifest](../data/blender/data/blender_evk3_events/manifest.csv) enthält 200 Simulationen mit jeweils einer H5-Datei, einer DAT-Datei und einer JSON-Datei mit Referenzdaten. H5 und DAT enthalten dieselbe Aufnahme. Für das Training genügt H5. Die vorhandene Aufteilung bleibt erhalten.

| Teilmenge | Intakt | Beschädigt | Gesamt |
|---|---:|---:|---:|
| Training | 70 | 70 | 140 |
| Validierung | 15 | 15 | 30 |
| Test | 15 | 15 | 30 |

| Klasse | Bedeutung | Blender-Subtypen |
|---|---|---|
| 0 | Intakt | `intact`, `splice_ok` |
| 1 | Beschädigt | `cut_strand`, `fray_chafing`, `core_out`, `necking_melt` |

Ein intakter Spleiß gehört zur Klasse 0. Fehlalarme bei Spleißen werden separat erfasst, weil sich dort die Seilstruktur auch ohne Schaden verändert.

Die simulierten Clips dauern 15,715 bis 25,593 ms. Die Eventrate beträgt rund 11,3 bis 15 Millionen Events pro Sekunde. Die abgebildete Seilbreite liegt zwischen 18,6 und 64 Pixeln bei 1280 × 720 Pixeln Sensorauflösung.

Die [realen Aufnahmen](../data/recorded/) liegen im Metavision-HDF5-Format vor. Bei einem beschädigten Seil ist die defekte Stelle nur während eines Teils der Aufnahme sichtbar. Für die spätere Auswertung gelten daher die annotierten Zeitintervalle. Ungeprüfte Abschnitte bleiben ohne Label.

## Vom Eventstrom zum Eingangstensor

1. **Zeitfenster wählen.** Für die erste Blender-Version wird pro Clip der Abschnitt von 2 ms einschließlich bis 14 ms ausschließlich verwendet. In allen 100 Schadensclips ist das Ziel laut JSON-Referenz in den geprüften Frames dieses Abschnitts zumindest teilweise sichtbar. Für intakte Clips gilt dieselbe Auswahl.
2. **Events vereinheitlichen.** Blender speichert die Spalten `[t, x, y, p]` unter `events`. Metavision verwendet die benannten Felder unter `CD/events`. Zeitstempel in Mikrosekunden auf denselben Fensterbeginn beziehen.
3. **Sechs Frames bilden.** Je 2 ms die Events in zwei getrennten Kanälen zählen. Kanal 0 erfasst OFF-Events, Kanal 1 ON-Events. Events an einer Zeitgrenze gehören zum folgenden Frame.
4. **Räumlich zusammenfassen.** Je 4 × 4 Sensorpixel bilden eine Zelle. Dadurch bleiben je nach Aufnahme ungefähr 5 bis 16 Zellen über die Seilbreite. Bei übersehenen feinen Schäden eine höhere Auflösung prüfen.

SpikingJelly verarbeitet die Sequenz im Multi-Step-Modus (`step_mode='m'`). Der Eingang hat die Form **[T, N, C, H, W] = [6, N, 2, 180, 320]**. N bezeichnet die Anzahl unabhängiger Fenster im Batch. Der Eingang enthält Eventanzahlen, die LIF-Schichten erzeugen binäre Spikes.

## Daten laden

[dataset.py](../dataset.py) liest die Blender-Aufteilung und Labels aus `manifest.csv`. Nur der Trainingsloader mischt die Samples. Beispiel aus dem Ordner `SpikingJelly`:

```python
from dataset import get_loader

loader = get_loader("train", batch_size=4)  # alternativ "val" oder "test"
frames, labels = next(iter(loader))
```

`frames` hat die Form `[6, N, 2, 180, 320]`, `labels` die Form `[N]`. Für reale IMX636-Aufnahmen liefert `read_recorded(path, start_us=0)` ein einzelnes 12-ms-Fenster ohne Label. Der Startzeitpunkt ist relativ zum ersten Event.

## Netzaufbau

```mermaid
flowchart TD
    A["6 Event-Frames je 2 ms"] --> B["Block 1 · 16 Kanäle"]
    B --> C["MaxPool · 90 × 160"]
    C --> D["Block 2 · 32 Kanäle"]
    D --> E["MaxPool · 45 × 80"]
    E --> F["Block 3 · 64 Kanäle"]
    F --> G["MaxPool · 22 × 40"]
    G --> H["Block 4 · 128 Kanäle"]
    H --> I["AdaptiveAvgPool · 2 × 4"]
    I --> J["Flatten · 1024 Merkmale"]
    J --> K["Linear · 2 Logits pro Schritt"]
    K --> L["Mittelwert über 6 Schritte"]
    L --> M{"Entscheidung"}
    M --> N["0 · Intakt"]
    M --> O["1 · Beschädigt"]
```

Jeder der vier Blöcke führt nacheinander eine 3 × 3-Faltung ohne Bias, Batch-Normalisierung und ein LIF-Neuron pro Ausgabeposition aus. Die Faltungen verwenden Schrittweite 1 und Padding 1. In den ersten drei Blöcken folgt jeweils Max-Pooling mit 2 × 2 und Schrittweite 2.

| Stufe | Operation | Ausgabe je Zeitschritt (C × H × W) |
|---|---|---|
| Eingang | OFF- und ON-Events | 2 × 180 × 320 |
| Block 1 | Conv2d → BatchNorm2d → LIFNode | 16 × 180 × 320 |
| Pooling 1 | MaxPool2d | 16 × 90 × 160 |
| Block 2 | Conv2d → BatchNorm2d → LIFNode | 32 × 90 × 160 |
| Pooling 2 | MaxPool2d | 32 × 45 × 80 |
| Block 3 | Conv2d → BatchNorm2d → LIFNode | 64 × 45 × 80 |
| Pooling 3 | MaxPool2d | 64 × 22 × 40 |
| Block 4 | Conv2d → BatchNorm2d → LIFNode | 128 × 22 × 40 |
| Räumliche Mittelung | AdaptiveAvgPool2d auf 2 × 4 | 128 × 2 × 4 |
| Flatten | Merkmale zusammenführen | 1024 |
| Linear | Zwei Klassenwerte mit Bias | 2 |
| Zeitliche Mittelung | Mittelwert der sechs Ausgaben | 2 pro Fenster |

**99.586 trainierbare Parameter** verteilen sich auf 97.056 Faltungsgewichte, 480 BatchNorm-Parameter und 2.050 Parameter der letzten linearen Schicht.

Die erste Faltung arbeitet vor dem Pooling auf der vollen Eingangsauflösung, um feine Kanten zu erfassen. Tiefere Schichten können räumlich größere Muster wie ausgefranste Fasern oder unterbrochene Flechtstrukturen verknüpfen. Das letzte Pooling erhält eine grobe räumliche Aufteilung. Die lineare Schicht liefert kontinuierliche Klassenwerte (Logits) ohne abschließendes LIF-Neuron.

### Neuronenzustand und Lernverfahren

| Einstellung | Startwert |
|---|---|
| Neuron | SpikingJelly LIFNode |
| Zeitkonstante τ | 2,0 in diskreten Zeitschritten |
| Feuerschwelle | 1,0 |
| Reset nach Spike | Hard Reset auf 0,0 |
| Gradient durch Reset | deaktiviert (detach_reset=True) |
| Surrogate Gradient | ATan mit α = 2,0 |

Innerhalb der sechs Schritte bleibt das Membranpotenzial erhalten. Vor jedem unabhängigen Batch werden alle Neuronenzustände zurückgesetzt. Der Hard Reset eines einzelnen Neurons nach einem Spike und das Zurücksetzen des gesamten Netzes zwischen Fenstern sind getrennte Vorgänge.

Beim Vorwärtslauf entstehen binäre Spikes. Beim Training liefert ATan die Ersatzableitung für die Rückpropagation durch die Zeit. Für die Inferenz entfällt diese Berechnung.

## Training und Bewertung

[train_glaider.py](../train_glaider.py) aus dem Ordner `SpikingJelly` in PowerShell starten. Der Befehl verwendet die Standardwerte für Epochen, Batchgröße und Lernrate. Das Skript nutzt CUDA, falls verfügbar, sonst die CPU.

```powershell
.\SpikingNeuralNetwork\.venv\Scripts\python.exe train_glaider.py --epochs 20 --batch-size 2 --lr 0.001
```

### Ablauf einer Epoche

```mermaid
flowchart TD
    A["140 Trainingsclips mischen"] --> B["Neuronenzustände und Gradienten zurücksetzen"]
    B --> C["Forward Pass und Kreuzentropie"]
    C --> D["Backpropagation über sechs Zeitschritte"]
    D --> E["Adam aktualisiert die Gewichte"]
    E --> F{"Weiterer Batch?"}
    F -->|Ja| B
    F -->|Nein| G["30 Clips ohne Gradienten validieren"]
    G --> H["Kennzahlen in history.csv schreiben"]
    H --> I{"Bisher bestes Ergebnis?"}
    I -->|Ja| J["best.pt speichern"]
    I -->|Nein| K["Epoche abschließen"]
    J --> K
```

Im Trainingsmodus berechnet `CrossEntropyLoss` den Verlust aus den zeitlich gemittelten Logits und den Labels. `loss.backward()` berechnet die Gradienten, `optimizer.step()` aktualisiert die Gewichte. Vor jedem unabhängigen Batch setzt `functional.reset_net(model)` die LIF-Zustände zurück, auch bei der Validierung. Dort bleiben Gewichte und BatchNorm-Statistiken unverändert.

### Ergebnisse und Modellauswahl

Jeder Lauf erzeugt einen eigenen Ordner unter `runs/<Zeitstempel>/`.

| Datei | Inhalt |
|---|---|
| `history.csv` | Eine Zeile pro Epoche mit Loss, Accuracy, Precision, Recall, F1 sowie TN, FP, FN und TP für Training und Validierung |
| `best.pt` | Modellgewichte und Puffer (`model`), Adam-Zustand (`optimizer`), Epoche (`epoch`) und Validierungswerte (`val`) |

**Für die Auswahl zählt der höchste Validierungs-F1 der Klasse 1 (beschädigt).** Bei gleichem F1 gewinnt der niedrigere Validierungsverlust. Sind beide Werte gleich, bleibt die frühere Version gespeichert. Bei 15 beschädigten Validierungsclips verändert ein einziger übersehener Schaden den Recall um rund 6,7 Prozentpunkte. Deshalb auch die Anzahl übersehener Schäden (`val_fn`) prüfen.

### Bestes Modell laden

Im folgenden Beispiel `<Zeitstempel>` durch den Ordnernamen des gewünschten Laufs ersetzen.

```python
import torch
from net import GlAIder

checkpoint = torch.load("runs/<Zeitstempel>/best.pt", map_location="cpu", weights_only=True)
model = GlAIder()
model.load_state_dict(checkpoint["model"])
model.eval()
print(checkpoint["epoch"], checkpoint["val"])
```

### Abschließende Bewertung

Die 30 Testclips bleiben während des Trainings unberührt. Erst nach der Modellauswahl und Festlegung der Entscheidungsschwelle auf den Testdaten auswerten. Fehler nach Schadensart, Schweregrad und Seilbreite untersuchen. Anschließend die gleiche Vorverarbeitung auf annotierte IMX636-Aufnahmen anwenden und den Einfluss von Geschwindigkeit, Hintergrund und Eventrate prüfen. Für Anpassung und unabhängige Bewertung unterschiedliche Seile oder Aufnahmen verwenden.

## Livebetrieb und Zielhardware

```mermaid
flowchart TD
    A["IMX636 · Eventstrom"] --> B["Events für 2 ms sammeln"]
    B --> C["Ringspeicher aktualisieren"]
    C --> D{"6 Frames vorhanden?"}
    D -->|Nein| B
    D -->|Ja| E["Netzzustand zurücksetzen"]
    E --> F["12-ms-Fenster auswerten"]
    F --> G{"Schadenswert über Schwelle?"}
    G -->|Ja| H["Meldung beginnen oder fortführen"]
    G -->|Nein| I["Offene Meldung beenden"]
    H --> B
    I --> B
```

Ein Ringspeicher hält sechs aufeinanderfolgende Frames. Alle 2 ms ersetzt der neue Frame den ältesten. Zwei aufeinanderfolgende Fenster teilen sich fünf von sechs Frames, entsprechend 83,3 % Überlappung.

| Größe | Ziel oder Bedeutung |
|---|---|
| 12 ms | Beobachtungsdauer bis zum ersten vollständigen Fenster |
| 2 ms | Abstand zwischen zwei Entscheidungen |
| 500 Hz | Angestrebte Entscheidungsrate bei ausreichendem Durchsatz |
| Ende-zu-Ende-Latenz | Vom Auftreten des Schadens bis zur Meldung auf der Zielhardware messen |

Für die erste Liveversion wird jedes Fenster mit zurückgesetztem Netz ausgewertet. Bei fortlaufendem Zustand darf nur der jeweils neue Frame eingespeist werden, da sonst Ereignisse mehrfach ins Membranpotenzial eingehen. Diese Variante erfordert eine eigene Validierung mit längeren Sequenzen.

Für den Betrieb zählen erkannte Schadensdurchläufe, verpasste Durchläufe, Fehlalarme pro Minute und die Zeit bis zur ersten Meldung. Mehrere aufeinanderfolgende positive Fenster desselben Schadens zu einer Meldung zusammenfassen.

Vor der Chipauswahl den Speicher für Membranpotenziale, die Spike-Raten je Schicht und den tatsächlichen Durchsatz messen. Danach die Unterstützung für LIF, Pooling und den linearen Ausgang prüfen. BatchNorm-Folding und Gewichtsquantisierung sind mögliche Optimierungen. Nach jeder Änderung die Erkennungsleistung erneut vergleichen.

## GlAIder im Betrieb

[Start-Detector.cmd](../Start-Detector.cmd) startet die lokale Anwendung auf http://127.0.0.1:8766/. Ein Modell aus `runs/*/best.pt` und eine HDF5-Aufnahme auswählen. **Scan recording** verarbeitet 12-ms-Fenster mit wahlweise 12 oder 2 ms Schrittweite. **Download CSV** exportiert die ausgewerteten Fenster mit Zeitstempeln, Score und Schwelle. Der Standardwert 0,5 ist unkalibriert.

**Connect IMX636** startet [camera_bridge.py](../camera_bridge.py) in einem separaten Python-3.10-Prozess. Dafür müssen NumPy und die passenden OpenEB-Bindings in diesem Interpreter verfügbar sein. Bei abweichendem Installationspfad vor dem Start `GLAIDER_CAMERA_PYTHON` auf die passende python.exe setzen. Der Livebetrieb wertet nur das jeweils neueste Fenster aus und zeigt die Anzahl übersprungener Fenster. Mit **Disconnect** die Kamera freigeben. Die Erkennung ist ein Forschungsprototyp und keine Freigabe zur Verwendung eines Seils.

### Getrennte Python-Umgebungen

[Start-Detector.cmd](../Start-Detector.cmd) startet die Inferenz in `.venv` (Python 3.14). Erst beim Klick auf **Connect IMX636** startet der Detektor die Kamera in `SpikingNeuralNetwork/.camera310` (Python 3.10, NumPy 1.26.4, h5py 3.16.0 und lokal eingerichtetes OpenEB). Ein manuelles Umschalten entfällt. Die Variable `GLAIDER_CAMERA_PYTHON` hat Vorrang vor diesem Standardpfad.

Für einen Test ohne Kamera im Projektordner `.\SpikingNeuralNetwork\.venv\Scripts\python.exe check_camera.py` ausführen. Der Test vergleicht sechs über OpenEB eingelesene DAT-Zeitfenster mit dem H5-Eingang derselben Simulation und führt anschließend das neueste gespeicherte Modell aus.
