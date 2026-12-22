# YOLO-Vergleich: Ergebnisse auf `val` und `test`

95-%-CI aus paired Bootstrap über Bilder (2000 Resamples). Konfidenzschwelle für alle drei Modelle 0.40, auf `val` gewählt und für `test` übernommen. Laufzeit: AMD Ryzen AI Max+ 395 (CPU).

**Korrektur der Auswertung:** Am Bildrand abgeschnittene Zellen sind in BBBC041 meist nicht annotiert, wurden früher aber als Fehlalarm gezählt (`cell` vortrainiert auf `val`: Precision 86.4 % statt 98.6 %). Vorhersagen ohne passende Annotation, die näher als 5 px am Rand liegen, werden jetzt für alle Verfahren ignoriert (`EDGE_MARGIN` in `src/detection_eval.py`). Mit 10 px statt 5 px ändern sich die F1-Werte um höchstens 0.1 Prozentpunkte. 

**Nachgerechnet:** Wir haben die Auswertung mit denselben Gewichten auf einem zweiten Rechner wiederholt (`runs/compare/val/` und `runs/compare/test/`). Beim Finden der Zellen weichen die F1-Werte um höchstens 0.2 Prozentpunkte ab, die Schlüsse bleiben gleich. Einzelne Werte seltener Klassen bei `YOLO stage e2e` unterscheiden sich um bis zu 4.3 Prozentpunkte (`ring` auf `val`: 66.7 statt 62.4), weil dort wenige Zellen viel ausmachen. Die Tabellen hier zeigen den ersten Lauf, die Laufzeiten hängen vom Rechner ab.

## Lokalisierung (klassen-agnostisch)

**Validierung (182 Bilder, 12'101 Zellen)**

| Pipeline | Precision (%) | Recall (%) | F1 [95 %-CI] | $\Delta$ F1 [95 %-CI] | Recall infiziert (%) | Zählfehler (%) | AP50 | ms/Bild |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **seg (Otsu + Watershed)** | 95.1 | 80.6 | 87.3 [84.8, 89.7] | Baseline | 72.5 | 11.3 | – | ~320 |
| **YOLO `cell` (vortrainiert, 100 Ep.)** | **98.6** | **99.3** | **98.9** [98.7, 99.2] | +11.7 [+9.3, +13.9] | **98.1** | **1.1** | **99.7** | 221 |
| **YOLO `cell --scratch` (100 Ep.)** | 98.0 | 99.1 | 98.5 [98.3, 98.8] | +11.3 [+9.0, +13.6] | 96.6 | 1.6 | 99.5 | 220 |
| **YOLO `stage` (End-to-End, 100 Ep.)** | 98.5 | 99.2 | 98.8 [98.6, 99.0] | +11.6 [+9.2, +13.9] | 90.9 | 1.3 | 99.6 | **200** |

**Test (120 Bilder, 5'917 Zellen, andere Kamera)**

| Pipeline | Precision (%) | Recall (%) | F1 [95 %-CI] | $\Delta$ F1 [95 %-CI] | Recall infiziert (%) | Zählfehler (%) | AP50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **seg (Otsu + Watershed)** | 91.8 | 73.0 | 81.3 [77.6, 84.8] | Baseline | 73.6 | 18.7 | – |
| **YOLO `cell` (vortrainiert)** | **98.3** | 93.4 | 95.8 [94.9, 96.6] | +14.5 [+11.6, +17.6] | **94.7** | 5.5 | 96.6 |
| **YOLO `cell --scratch`** | 97.7 | 93.3 | 95.4 [94.2, 96.5] | +14.1 [+11.4, +17.0] | 92.1 | 5.4 | 96.0 |
| **YOLO `stage` (End-to-End)** | 97.5 | **96.0** | **96.8** [96.2, 97.3] | +15.4 [+12.1, +19.0] | 88.8 | **3.8** | **98.1** |

## Wie genau sitzen die Boxen?

| F1 (%) auf `val` | IoU 0.3 | IoU 0.5 (Standard) | IoU 0.75 |
| :--- | :---: | :---: | :---: |
| Otsu + Watershed | 90.2 | 87.3 | 62.9 |
| YOLO `cell` (vortrainiert) | 98.9 | 98.9 | **96.6** |
| YOLO `cell --scratch` | 98.6 | 98.5 | 74.0 |
| YOLO `stage` | 98.8 | 98.8 | 94.9 |

Schwellen jeweils neu auf `val` gewählt, Details in `runs/compare/val_iou030/` und `val_iou075/`.

## End-to-End-Performance von `YOLO stage e2e` (Box UND Klasse korrekt)

| Split | Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 `rbc` | F1 `leukocyte` | F1 `ring` | F1 `trophozoite` | F1 `schizont` | F1 `gametocyte` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validierung** | 76.7 | 91.0 | 88.8 | 0.54 | 88.5 | 98.9 | 93.8 | 62.4 | 86.6 | 48.8 | 70.0 |
| **Test** (5 Klassen, ohne Leukozyten) | 33.5 | 51.5 | 37.6 | 3.50 | 66.1 | 95.8 | – | 26.7 | 45.1 | 0.0 | 0.0 |

## Kurzfazit

* **Deutlicher Vorsprung von YOLO bei der Lokalisierung:** Alle drei YOLO-Varianten übertreffen Otsu + Watershed im F1-Score um 11 bis 12 Prozentpunkte auf der Validierung und um 14 bis 15 Prozentpunkte im Test (alle Konfidenzintervalle klar über 0). Auf der CPU sind sie rund ein Drittel schneller (200–221 ms vs. ~320 ms/Bild).
* **Die Segmentierung verpasst Zellen:** Ihre Precision ist mit 95.1 % gut, sie findet aber nur 72.5 % der infizierten Zellen. Was hier fehlt, kann das nachgeschaltete CNN nicht mehr erkennen.
* **Vortraining bringt vor allem genauere Boxen:** Bei IoU 0.75 fällt `--scratch` auf 74.0 % F1, das vortrainierte Modell bleibt bei 96.6 %. Beim blossen Finden (IoU 0.5) ist der Unterschied klein: Das vortrainierte `cell`-Modell findet auf der Validierung 314 von 320 infizierten Zellen, `--scratch` 309 (+1.6 Prozentpunkte, 95-%-CI [−0.8, +4.2], nicht gesichert). Im Test beträgt der Vorsprung +2.6 Prozentpunkte [+0.6, +5.1].
* **Die Lokalisierung verträgt den Kamerawechsel, die Stadien-Klassifikation von YOLO nicht:** `YOLO stage` findet im Test 88.8 % der infizierten Zellen, erkennt aber nur 37.6 % als infiziert. 155 der 303 infizierten Zellen werden als `rbc` eingestuft, und kein Schizont und kein Gametozyt wird richtig erkannt.
