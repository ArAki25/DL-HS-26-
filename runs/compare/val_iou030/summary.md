# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 97.8 | 83.7 | 90.2 [88.2, 92.1] | Baseline | 81.9 | 10.8 | – | 226 |
| yolo:cell_pretrained_Model1 | 98.5 | 99.4 | 98.9 [98.7, 99.2] | +8.8 [+7.0, +10.6] | 99.1 | 1.2 | 99.7 | 195 |
| yolo:cell_scratch_Model2 | 98.0 | 99.2 | 98.6 [98.3, 98.9] | +8.4 [+6.7, +10.2] | 96.9 | 1.7 | 99.6 | 191 |
| yolo:stage_e2e_Model3 | 98.5 | 99.1 | 98.8 [98.6, 99.0] | +8.6 [+6.9, +10.5] | 91.2 | 1.4 | 99.6 | 182 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo:stage_e2e_Model3 e2e | 75.7 | Baseline | 92.0 | 89.4 | 0.55 | 88.5 | 98.9 | 90.3 | 66.7 | 86.9 | 45.0 | 66.7 |
