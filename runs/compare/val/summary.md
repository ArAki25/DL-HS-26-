# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 95.1 | 80.7 | 87.3 [84.8, 89.7] | Baseline | 72.8 | 11.3 | – | 229 |
| yolo:cell_pretrained_Model1 | 98.5 | 99.3 | 98.9 [98.6, 99.1] | +11.6 [+9.3, +13.9] | 98.1 | 1.2 | 99.7 | 159 |
| yolo:cell_scratch_Model2 | 97.9 | 99.1 | 98.5 [98.2, 98.8] | +11.2 [+8.9, +13.5] | 96.6 | 1.7 | 99.5 | 150 |
| yolo:stage_e2e_Model3 | 98.5 | 99.1 | 98.8 [98.6, 99.0] | +11.5 [+9.2, +13.9] | 90.9 | 1.4 | 99.6 | 150 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo:stage_e2e_Model3 e2e | 75.7 | Baseline | 91.6 | 89.1 | 0.55 | 88.5 | 98.9 | 90.3 | 66.7 | 86.4 | 45.0 | 66.7 |
