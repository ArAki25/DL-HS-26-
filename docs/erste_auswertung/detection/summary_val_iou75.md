# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 55.4 | 57.8 | 56.6 [53.0, 59.9] | Baseline | 55.6 | 18.1 | – | 242 |
| yolo:cell_pretrained_Model1 | 86.9 | 91.5 | 89.1 [88.0, 90.1] | +32.6 [+30.0, +35.3] | 89.7 | 10.8 | 89.3 | 175 |
| yolo:cell_scratch_Model2 | 67.4 | 70.7 | 69.0 [65.9, 71.9] | +12.4 [+8.1, +16.6] | 52.8 | 10.4 | 54.6 | 169 |
| yolo:stage_e2e_Model3 | 85.6 | 91.1 | 88.2 [87.1, 89.2] | +31.7 [+29.0, +34.5] | 51.2 | 9.1 | 88.0 | 164 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seg+cnn | 52.4 [45.4, 59.0] | Baseline | 50.8 | 52.5 | 1.23 | 93.9 | 56.5 | 57.1 | 60.4 | 39.5 | 40.7 | 60.0 |
| yolo:cell_pretrained_Model1+cnn | 74.9 [69.8, 79.5] | +22.6 [+17.0, +28.3] | 86.5 | 85.9 | 0.71 | 93.9 | 88.9 | 82.8 | 69.6 | 80.6 | 57.7 | 70.0 |
| yolo:cell_scratch_Model2+cnn | 48.9 [41.4, 56.2] | -3.4 [-11.9, +5.5] | 51.0 | 49.1 | 0.97 | 91.6 | 69.3 | 51.6 | 49.5 | 40.0 | 42.3 | 40.9 |
| yolo:stage_e2e_Model3+cnn | 53.1 [46.9, 58.4] | +0.7 [-7.3, +8.0] | 62.1 | 48.1 | 1.73 | 51.9 | 88.6 | 71.4 | 66.7 | 62.4 | 0.0 | 29.6 |
| yolo:stage_e2e_Model3 e2e | 55.5 [50.2, 60.3] | +3.2 [-4.9, +10.3] | 65.2 | 50.0 | 1.60 | 54.2 | 88.7 | 71.4 | 68.8 | 62.9 | 0.0 | 41.4 |
| yolo:stage_e2e_Model3 e2e-pc | 71.4 [65.3, 76.9] | +19.0 [+11.1, +26.3] | 85.5 | 83.8 | 0.70 | 90.8 | 88.7 | 73.3 | 68.2 | 78.9 | 52.5 | 66.7 |

## Paarweise Differenzen, Lokalisierungs-F1

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -32.6 | [-35.3, -30.0] | ja |
| seg vs yolo:cell_scratch_Model2 | -12.4 | [-16.6, -8.1] | ja |
| seg vs yolo:stage_e2e_Model3 | -31.7 | [-34.5, -29.0] | ja |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | +20.1 | [+17.2, +23.1] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | +0.9 | [+0.4, +1.4] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | -19.2 | [-22.1, -16.5] | ja |

## Paarweise Differenzen, Recall infizierter Zellen (Lokalisierung)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -34.1 | [-41.4, -26.3] | ja |
| seg vs yolo:cell_scratch_Model2 | +2.8 | [-4.4, +11.6] | nein |
| seg vs yolo:stage_e2e_Model3 | +4.4 | [-7.2, +17.0] | nein |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | +36.9 | [+31.0, +42.7] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | +38.4 | [+31.4, +46.3] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | +1.6 | [-8.4, +12.3] | nein |

## Paarweise Differenzen, ganze Pipeline: Macro-F1 (vorh.)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -22.6 | [-28.3, -17.0] | ja |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | +3.4 | [-5.5, +11.9] | nein |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | -0.7 | [-8.0, +7.3] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | -3.2 | [-10.3, +4.9] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | -19.0 | [-26.3, -11.1] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +26.0 | [+18.9, +32.0] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +21.8 | [+16.4, +27.4] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +19.4 | [+12.9, +25.3] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | +3.6 | [-2.1, +8.8] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | -4.2 | [-12.2, +3.6] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | -6.6 | [-14.9, +1.6] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | -22.4 | [-29.8, -15.2] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | -2.4 | [-6.3, +0.9] | nein |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | -18.3 | [-24.5, -12.2] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -15.8 | [-21.0, -10.5] | ja |

## Paarweise Differenzen, ganze Pipeline: Recall infiziert

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -33.4 | [-40.5, -25.4] | ja |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | +3.4 | [-3.7, +12.1] | nein |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | +4.4 | [-7.3, +16.7] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | +2.5 | [-9.3, +15.0] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | -31.2 | [-39.4, -21.9] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +36.9 | [+30.7, +42.7] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +37.8 | [+31.2, +45.6] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +35.9 | [+29.1, +44.0] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | +2.2 | [-1.7, +6.5] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | +0.9 | [-9.0, +11.5] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | -0.9 | [-10.5, +9.4] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | -34.7 | [-40.6, -28.5] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | -1.9 | [-3.5, -0.6] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | -35.6 | [-43.1, -29.2] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -33.8 | [-41.3, -27.2] | ja |

## Recall infizierter Zellen (Lokalisierung), 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg | 55.6 | [48.2, 64.4] |
| yolo:cell_pretrained_Model1 | 89.7 | [84.9, 94.3] |
| yolo:cell_scratch_Model2 | 52.8 | [47.0, 58.4] |
| yolo:stage_e2e_Model3 | 51.2 | [43.5, 58.9] |

## Recall infiziert, ganze Pipeline, 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg+cnn | 52.5 | [45.3, 61.2] |
| yolo:cell_pretrained_Model1+cnn | 85.9 | [80.5, 90.6] |
| yolo:cell_scratch_Model2+cnn | 49.1 | [43.3, 54.9] |
| yolo:stage_e2e_Model3+cnn | 48.1 | [40.1, 55.4] |
| yolo:stage_e2e_Model3 e2e | 50.0 | [41.9, 57.5] |
| yolo:stage_e2e_Model3 e2e-pc | 83.8 | [79.1, 88.0] |
