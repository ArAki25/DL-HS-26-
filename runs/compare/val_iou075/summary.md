# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 69.0 | 57.8 | 62.9 [59.0, 66.7] | Baseline | 55.6 | 12.0 | – | 233 |
| yolo:cell_pretrained_Model1 | 96.3 | 96.8 | 96.6 [95.7, 97.3] | +33.7 [+30.4, +37.0] | 95.3 | 1.1 | 96.2 | 204 |
| yolo:cell_scratch_Model2 | 74.5 | 73.5 | 74.0 [70.8, 76.8] | +11.1 [+6.2, +15.8] | 57.2 | 2.4 | 57.6 | 185 |
| yolo:stage_e2e_Model3 | 94.7 | 95.0 | 94.9 [93.9, 95.7] | +32.0 [+28.7, +35.3] | 84.4 | 1.5 | 93.5 | 179 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo:stage_e2e_Model3 e2e | 68.0 | Baseline | 86.0 | 82.8 | 0.60 | 86.3 | 95.0 | 71.0 | 66.0 | 80.6 | 35.9 | 59.5 |
