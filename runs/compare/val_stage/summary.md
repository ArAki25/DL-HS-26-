# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 77.4 | 80.6 | 79.0 [76.7, 81.2] | Baseline | 72.5 | 18.0 | – | 302 |
| yolo:20261205-1306_stage_yolo26n | 87.3 | 96.2 | 91.5 [91.1, 92.0] | +12.6 [+10.5, +14.6] | 62.2 | 11.3 | 93.8 | 200 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo:20261205-1306_stage_yolo26n e2e | 64.7 | Baseline | 74.7 | 60.9 | 1.38 | 64.1 | 91.8 | 93.3 | 69.5 | 73.2 | 18.8 | 41.4 |
