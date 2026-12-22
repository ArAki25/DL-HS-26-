# Vergleich: klassische Segmentierung vs. YOLO

Die Hauptpipeline findet Zellen ohne Objektdetektor (Otsu + Watershed, `src/segmentation.py`) und klassifiziert sie mit einem eigenen CNN. Dieser Vergleich prüft, ob ein gelernter Detektor besser wäre. Er **ersetzt nichts**: eigene Skripte, eigene Abhängigkeiten (`requirements-yolo.txt`), die Hauptpipeline läuft auch ohne YOLO.

## Grundsätzlicher Unterschied

**Die Hauptpipeline findet Zellen mit festen, von Hand gesetzten Regeln. YOLO lernt aus annotierten Beispielen, wie Zellen aussehen.**

**Hauptpipeline: klassische Segmentierung, danach Klassifikation.** Zwei getrennte Stufen:

1. **Zellen finden** (`src/segmentation.py`, ohne Lernen):
   - Graubild, dann Otsu-Schwelle: Was dunkler als der Hintergrund ist, gilt als Zelle.
   - Löcher füllen, weil Erythrozyten in der Mitte heller sind.
   - Distanztransformation und Watershed trennen Zellen, die sich berühren.
   - Jede Region wird zu einer Box.
2. **Klassifizieren:** Jede Box wird ausgeschnitten, auf 96 px gebracht und vom eigenen CNN einem Stadium zugeordnet.

Gelernt wird nur in Stufe 2. Stufe 1 beruht auf festen Annahmen: Zellen sind dunkler als der Hintergrund, etwa rund und etwa gleich gross.

**YOLO: ein gelernter Detektor in einem Schritt.** Ein einziges neuronales Netz bekommt das ganze Bild. In einem Durchlauf gibt es für jede Zelle eine Box, einen Konfidenzwert und eine Klasse aus. Was eine Zelle ist und wo ihre Grenzen liegen, lernt das Netz aus den annotierten Boxen. Es gibt keine fest einprogrammierte Regel.

| | Hauptpipeline | YOLO |
|---|---|---|
| **Prinzip** | Regeln (Helligkeit, Form, Distanz) | aus Daten gelernte Merkmale |
| **Annotationen fürs Finden** | keine (nur 3 einmal kalibrierte Parameter) | Box-Annotationen nötig |
| **Aufbau** | zweistufig: erst finden, dann klassifizieren | einstufig: beides gleichzeitig |
| **Ausgabe** | Boxen ohne Konfidenz | Boxen mit Konfidenz, Schwelle einstellbar |
| **Auflösung pro Zelle beim Klassifizieren** | 96 px, eigener Ausschnitt | ca. 48 px, Merkmale aus dem ganzen Bild |
| **Seltene Stadien** | Balanced Sampler im CNN | kein Ausgleich der seltenen Klassen |
| **Andere Kamera (Domain Shift)** | Otsu berechnet die Schwelle pro Bild neu | feste Gewichte, kennt nur die Trainingsverteilung |
| **Typische Fehler** | Zellhaufen falsch getrennt, Schmutz, Boxen etwas zu klein (blasser Rand fehlt) | unbekannte Färbung oder Kamera, seltene Klassen, dicht überlappende Zellen |
| **Nachvollziehbarkeit** | jeder Schritt einzeln prüfbar | Black Box |
| **Rechenaufwand** | CPU, keine Modellgewichte | Training auf der GPU, Inferenz trotzdem leicht (YOLO26n: ca. 2,4 M Parameter) |

Was das für den Vergleich heisst:

- **Grenze der Hauptpipeline:** Wo ihre Annahmen nicht stimmen, versagt sie. Typisch sind überlappende Zellen ohne klaren "Sattel" zwischen den Distanzmaxima, oder Zellen, die nicht dunkler sind als der Hintergrund. YOLO kann solche Fälle lernen, wenn sie in den Trainingsdaten vorkommen.
- **Grenze von YOLO:** YOLO ist nur so gut wie die Trainingsverteilung. Das Test-Set kommt von einer anderen Kamera. Wir hatten vermutet, dass die Regel-Methode dort robuster ist, weil Otsu sich jedem Bild neu anpasst. Gemessen haben wir das Gegenteil (siehe "Erwartung und Ergebnis").
- **Zweistufig gegen einstufig:** Die Hauptpipeline trennt die beiden Aufgaben. So kann das CNN auf hoch aufgelösten Zellausschnitten mit ausgeglichenen Klassen lernen. YOLO muss beides mit denselben Merkmalen lösen. Darum vergleicht `yolo+cnn` YOLO nur als Zellfinder, mit dem eigenen CNN als Klassifikator.
- **Wo das Deep Learning steckt:** In der Hauptpipeline steckt das Deep Learning nur in der Klassifikation, bei YOLO auch im Finden der Zellen. Das bessere YOLO-Ergebnis kostet also Annotationsaufwand und Nachvollziehbarkeit.

### Einordnung: Ist die Hauptpipeline Deep Learning?

Nicht durchgehend. Die Hauptpipeline ist **hybrid**: Die Zellen findet klassische Bildverarbeitung, Deep Learning steckt nur in der Klassifikation.

| Schritt | Datei | Was es ist |
|---|---|---|
| Farbnormalisierung (Weissabgleich, Reinhard im LAB-Raum) | `src/stain.py` | klassische Bildverarbeitung, nichts wird gelernt |
| Zellen finden (Otsu, Morphologie, Distanztransformation, Watershed) | `src/segmentation.py` | klassische Bildverarbeitung, nichts wird gelernt |
| Zellgrösse schätzen | `src/segmentation.py` | klassisch: Regionen-Statistik plus ein einmal kalibrierter Faktor |
| Stadium bestimmen | `src/models.py`, `src/engine.py` | **Deep Learning**: CNN, mit Backpropagation auf annotierten Zellen trainiert |
| Ausstrich-Klassifikation (Multi-Label) | `simplecnn-deep` | **Deep Learning** |

Drei Begriffe, die man auseinanderhalten muss:

- **Klassische Bildverarbeitung:** feste, von Hand entworfene Operationen ohne Training. Dazu gehört die Segmentierung.
- **Klassisches Machine Learning:** gelernte Modelle wie SVM oder Random Forest auf Merkmalen, die man von Hand definiert (Fläche, Farbe, Textur). Das wird im Projekt **nicht** verwendet.
- **Deep Learning:** Das Netz lernt die Merkmale selbst aus den Pixeln. Dazu gehört das Zell-CNN. Die Architektur ist eher klassisch, im VGG-Stil: Conv-BN-ReLU-Blöcke, Global Average Pooling, ein Linear-Kopf. Keine Residual-Verbindungen, kein Attention.

"Klassisches Deep Learning" ist kein feststehender Begriff. Genauer ist: *"zweistufige, hybride Pipeline aus klassischer Segmentierung (Otsu + Watershed) und CNN-basierter Klassifikation"*.

Der Unterschied zu YOLO liegt genau hier: In der Hauptpipeline ist nur die Klassifikation gelernt, bei YOLO auch das Finden der Zellen. Das ist der Kern des Vergleichs.

## Forschungsfragen

1. **Lokalisierung:** Findet YOLO die annotierten Zellen besser (Precision, Recall, vor allem Recall *infizierter* Zellen) als die Segmentierung, und bleibt das unter Domain Shift (Test = andere Kamera) so?
2. **Wo entsteht der Gewinn?** Ist ein Vorteil von YOLO in der Gesamtpipeline auf die besseren Boxen zurückzuführen oder darauf, dass YOLO auch klassifiziert?
3. **Kosten:** Laufzeit pro Bild, Modellgrösse, Annotationsbedarf (relevant für Smartphone-Mikroskope).

## Pipelines

| Name | Boxen | Klasse | beantwortet |
|---|---|---|---|
| `seg` | Otsu + Watershed | – | Baseline Lokalisierung |
| `yolo:<run>` | YOLO, Klassen ignoriert | – | Frage 1 |
| `seg+cnn` | Otsu + Watershed | Zell-CNN | Hauptpipeline (= `predict.py`) |
| `yolo:<run>+cnn` | YOLO | dasselbe Zell-CNN | Frage 2: nur der Detektor ist ausgetauscht |
| `yolo:<run> e2e` | YOLO (`--mode stage`) | YOLO selbst | Frage 2: Single-Stage gegen Two-Stage |

`seg+cnn` gegen `yolo+cnn` ist die sauberste Ablation: der Klassifikator ist identisch, also kommt jede Differenz vom Detektor. `yolo+cnn` gegen `yolo e2e` zeigt, ob der YOLO-Klassifikationskopf mit dem spezialisierten Zell-CNN mithalten kann.

## Was den Vergleich fair macht

| Faktor | Umsetzung |
|---|---|
| Daten-Split | `assign_splits` (Seed 42), identisch zur Hauptpipeline; YOLO sieht val/test nie beim Training |
| Farbnormalisierung | derselbe `StainNormalizer` (aus `normalization.json` bzw. dem Zell-Checkpoint), für Export *und* Inferenz; Abweichungen werden gewarnt |
| Vergrösserung | Bilder werden vor YOLO auf feste Zellgrösse skaliert (`estimate_cell_diameter`, ohne Annotation), dieselbe Idee wie bei der Segmentierung. Ablation: `prepare_yolo.py --cell-px 0` |
| Zuordnung | ein Code für alle (`src/detection_eval.py`): greedy nach IoU, identisch zu `evaluate_segmentation.py` |
| `difficult`-Zellen | weder GT noch Hintergrund: Treffer darauf werden für *alle* Methoden ignoriert (wie COCO "crowd") |
| Zellen am Bildrand | meist nicht annotiert: Vorhersagen ohne passende Annotation, die näher als 5 px am Rand liegen, werden für *alle* Methoden ignoriert |
| Schwelle | YOLO-Konfidenz wird auf **val** gewählt (max. Lokalisierungs-F1) und für **test** übernommen. AP50 wird zusätzlich schwellenunabhängig berichtet |
| Unsicherheit | paired Bootstrap über Bilder (2000 Resamples): CI für jede Metrik und für die Differenz zur Hauptpipeline. Bilder sind die unabhängige Einheit, nicht Zellen |
| Vortraining | Standard: COCO-vortrainiert. `--scratch` als fairere Variante gegenüber dem von Grund auf trainierten `simplecnn` |

**Was sich nicht angleichen lässt:** YOLO lernt aus den Boxen (überwacht), die Segmentierung braucht keine Annotationen, nur drei einmal kalibrierte Parameter. Der Gewinn durch YOLO kostet also Annotationsaufwand. Ausserdem haben Segmentierungs-Boxen einen systematischen Grössenfehler (die Maske verpasst den blassen Zellrand). Deshalb haben wir zusätzlich mit IoU 0.3 und 0.75 ausgewertet (siehe [yolo_val_results.md](yolo_val_results.md)). So sieht man, ob ein Unterschied an der Erkennung oder nur an der Passform der Boxen liegt.

## Metriken

- **Lokalisierung:** Precision, Recall, F1, Recall infizierter Zellen (*was hier fehlt, kann kein Klassifikator retten*), relativer Zählfehler pro Bild, AP50 (nur YOLO, die Segmentierung hat keinen Score).
- **Gesamtpipeline:** Detektions-Konfusionsmatrix mit Hintergrund-Zeile/-Spalte. Ein Treffer zählt nur, wenn Box (IoU ≥ 0.5) *und* Klasse stimmen. Daraus: F1 pro Stadium, `macro_f1_present` (wie in `engine.py`), F1/Recall infiziert, **Parasitämie-MAE** in Prozentpunkten (klinisch die eigentliche Zielgrösse) und Sensitivität auf Bild-Ebene.
- **Kosten:** ms/Bild für Detektor bzw. Segmentierung, ms/Zelle für das CNN, auf demselben Gerät.

## Erwartung und Ergebnis

Die Erwartungen haben wir vor den Messungen aufgeschrieben. Die Zahlen stehen in [yolo_val_results.md](yolo_val_results.md).

| | Erwartung | Ergebnis |
|---|---|---|
| **Finden, val** | YOLO findet mehr Zellen, vor allem bei Zellhaufen | **Bestätigt.** F1 98.9 % statt 87.3 %, Recall infizierter Zellen 98.1 % statt 72.5 % |
| **Finden, test** | offen: Otsu passt sich jedem Bild an, YOLO kennt die Test-Kamera nicht | **YOLO ist robuster.** Es verliert 3 Prozentpunkte F1 (98.9 auf 95.8 %), die Segmentierung 6 (87.3 auf 81.3 %) |
| **Finden und Einordnen** | YOLO allein ist bei seltenen Stadien schwach, weil es seltene Klassen nicht ausgleicht und Zellen nur mit ca. 48 px sieht | **Passt dazu.** `schizont` erreicht auf val nur F1 48.8 %, im Test wird kein Schizont und kein Gametozyt richtig erkannt. Die einzelnen Ursachen haben wir nicht getrennt getestet |
| **Kosten** | Die Segmentierung ist schnell genug und braucht kein Training | **Nur teilweise.** YOLO ist auf der CPU sogar rund ein Drittel schneller, braucht aber annotierte Boxen und ein Training |

`seg+cnn` und `yolo+cnn` haben wir mit `ResNet-18` ausgewertet, siehe [zweite Auswertung](zweite_auswertung/README.md). Mit unserem `SimpleCNN` fehlt das noch, der Code dafür ist vorhanden (`--cell-model`).

## Ablauf

```bash
pip install -r requirements-yolo.txt
python scripts/prepare_yolo.py --mode cell && python scripts/prepare_yolo.py --mode stage
python scripts/train_yolo.py --mode cell                    # vortrainiert
python scripts/train_yolo.py --mode cell --scratch          # Ablation Vortraining
python scripts/train_yolo.py --mode stage
python scripts/compare_detection.py --split val --show 3 \
    --yolo runs/yolo/<cell>/weights/best.pt --yolo runs/yolo/<cell_scratch>/weights/best.pt \
    --yolo runs/yolo/<stage>/weights/best.pt --cell-model runs/<stage-cnn>/best.pt
python scripts/compare_detection.py --split val --iou 0.3 --out runs/compare/val_iou030 ...
python scripts/compare_detection.py --split test ...        # einmal, ganz am Schluss
```

Für `--split test` werden die Schwellen aus `runs/compare/val/operating_points.json` gelesen. Gibt es dort für einen Run keine Schwelle, bricht das Skript ab, statt auf test zu optimieren.

## Grenzen

- Val hat nur ca. 180 Bilder, test 120: Die Bootstrap-CIs für seltene Stadien (wenige Dutzend Zellen) sind breit. Differenzen, deren CI die 0 enthält, zählen wir nicht als Gewinn.
- Es gibt nur einen Seed pro Modell. Für belastbarere Aussagen bräuchte es mehrere Seeds pro Konfiguration.
- Der YOLO-Recall hängt von `max_det` ab (hier 1000, Ultralytics-Standard wäre 300) und bei NMS-basierten Modellen (YOLO11) von der NMS-IoU. YOLO26 arbeitet standardmässig ohne NMS.
