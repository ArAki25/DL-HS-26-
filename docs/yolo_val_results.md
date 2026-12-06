# YOLO-Vergleich – Ergebnisse auf Split `val`

Auswertung auf 182 Validierungsbildern (12'101 Zellen), 95 %-CI aus paired Bootstrap über Bilder. Hardware: AMD Ryzen AI Max+ 395 (CPU).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg (Otsu + Watershed) | 77.4 | 80.6 | 79.0 [76.7, 81.2] | Baseline | 72.5 | 18.0 | – | ~320 |
| YOLO `cell` (vortrainiert, 100 Ep.) | 86.4 | 95.9 | 90.9 [90.4, 91.4] | +11.9 [+10.0, +13.9] | **93.8** | 13.0 | 92.5 | 221 |
| YOLO `cell --scratch` (100 Ep.) | **87.5** | 96.1 | **91.6** [91.2, 92.1] | +12.7 [+10.7, +14.6] | 86.9 | 12.5 | **95.1** | 220 |
| YOLO `stage` (End-to-End, 100 Ep.) | 87.3 | **96.2** | 91.5 [91.1, 92.0] | +12.6 [+10.5, +14.6] | 62.2 | **11.3** | 93.8 | **200** |

## End-to-End-Pipeline (`stage`, Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO `stage` e2e | 64.7 | 74.7 | 60.9 | 1.38 | 64.1 | 91.8 | 93.3 | 69.5 | 73.2 | 18.8 | 41.4 |

## Kurzfazit (`val`)

* **Deutlicher Vorsprung gegenüber `seg`:** Alle drei YOLO-Varianten schlagen Otsu + Watershed um rund +12 Prozentpunkte im F1-Score und sind auf der CPU gleichzeitig rund ein Drittel schneller.
* **Vortraining hilft bei infizierten Zellen:** `cell --scratch` hat zwar den leicht höheren Gesamt-F1 (91.6 % vs. 90.9 %), aber das vortrainierte `cell`-Modell findet deutlich mehr infizierte Zellen (**93.8 %** vs. 86.9 % Recall).
* **End-to-End (`stage`) leidet unter Klassen-Ungleichgewicht:** Bei seltenen Stadien (`schizont` 18.8 %, `gametocyte` 41.4 %) bricht die Erkennung ein, wodurch der Recall auf infizierten Zellen auf 62.2 % fällt. Für die Hauptpipeline ist daher **YOLO `cell` (vortrainiert) + spezialisiertes Zell-CNN** der beste Ansatz.
