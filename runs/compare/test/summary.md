# Segmentierung vs. YOLO, Split `test`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 91.8 | 72.9 | 81.3 [77.6, 84.7] | Baseline | 73.3 | 18.8 | – | 273 |
| yolo:cell_pretrained_Model1 | 98.2 | 93.9 | 96.0 [95.2, 96.8] | +14.8 [+11.9, +18.0] | 95.4 | 5.0 | 96.6 | 166 |
| yolo:cell_scratch_Model2 | 97.6 | 93.3 | 95.4 [94.2, 96.4] | +14.2 [+11.4, +17.1] | 91.7 | 5.4 | 96.1 | 166 |
| yolo:stage_e2e_Model3 | 97.4 | 96.0 | 96.7 [96.1, 97.2] | +15.4 [+12.1, +18.9] | 88.1 | 3.8 | 98.1 | 168 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo:stage_e2e_Model3 e2e | 32.7 | Baseline | 48.4 | 36.0 | 3.45 | 67.0 | 95.8 | 0.0 | 23.6 | 43.9 | 0.0 | 0.0 |
