# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 80.2 | 83.7 | 81.9 [80.1, 83.6] | Baseline | 81.9 | 18.1 | – | 242 |
| yolo:cell_pretrained_Model1 | 86.4 | 95.9 | 90.9 [90.3, 91.4] | +9.0 [+7.6, +10.5] | 94.1 | 13.0 | 92.5 | 175 |
| yolo:cell_scratch_Model2 | 87.7 | 96.1 | 91.7 [91.3, 92.2] | +9.8 [+8.4, +11.3] | 86.6 | 12.1 | 95.2 | 169 |
| yolo:stage_e2e_Model3 | 87.3 | 96.2 | 91.5 [91.0, 92.0] | +9.6 [+8.2, +11.2] | 63.1 | 11.2 | 93.8 | 164 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seg+cnn | 68.2 [62.6, 73.9] | Baseline | 73.7 | 75.6 | 1.20 | 93.9 | 81.7 | 80.0 | 62.3 | 64.2 | 57.7 | 63.4 |
| yolo:cell_pretrained_Model1+cnn | 75.3 [70.0, 79.9] | +7.1 [+2.0, +12.2] | 88.8 | 90.0 | 0.76 | 94.7 | 90.6 | 82.8 | 68.4 | 82.6 | 57.7 | 70.0 |
| yolo:cell_scratch_Model2+cnn | 75.1 [69.7, 79.5] | +6.9 [+0.8, +12.0] | 85.3 | 80.9 | 0.91 | 91.6 | 91.6 | 90.3 | 69.9 | 77.9 | 57.1 | 63.6 |
| yolo:stage_e2e_Model3+cnn | 61.8 [55.0, 66.8] | -6.4 [-13.9, -0.7] | 72.1 | 59.7 | 1.52 | 61.1 | 91.7 | 89.7 | 68.6 | 73.6 | 12.5 | 34.5 |
| yolo:stage_e2e_Model3 e2e | 64.8 [57.5, 70.1] | -3.5 [-11.6, +2.8] | 75.0 | 61.3 | 1.39 | 64.1 | 91.8 | 89.7 | 68.1 | 73.6 | 18.8 | 46.7 |
| yolo:stage_e2e_Model3 e2e-pc | 77.0 [70.8, 81.7] | +8.8 [+1.0, +15.0] | 89.9 | 87.8 | 0.71 | 90.1 | 91.9 | 93.3 | 68.2 | 84.4 | 57.6 | 66.7 |

## Paarweise Differenzen, Lokalisierungs-F1

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -9.0 | [-10.5, -7.6] | ja |
| seg vs yolo:cell_scratch_Model2 | -9.8 | [-11.3, -8.4] | ja |
| seg vs yolo:stage_e2e_Model3 | -9.6 | [-11.2, -8.2] | ja |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | -0.8 | [-1.1, -0.5] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | -0.6 | [-0.9, -0.4] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | +0.2 | [-0.1, +0.5] | nein |

## Paarweise Differenzen, Recall infizierter Zellen (Lokalisierung)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -12.2 | [-18.1, -6.5] | ja |
| seg vs yolo:cell_scratch_Model2 | -4.7 | [-9.2, -0.7] | ja |
| seg vs yolo:stage_e2e_Model3 | +18.8 | [+8.8, +28.9] | ja |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | +7.5 | [+3.7, +11.4] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | +30.9 | [+24.5, +38.1] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | +23.4 | [+15.3, +32.4] | ja |

## Paarweise Differenzen, ganze Pipeline: Macro-F1 (vorh.)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -7.1 | [-12.2, -2.0] | ja |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | -6.9 | [-12.0, -0.8] | ja |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | +6.4 | [+0.7, +13.9] | ja |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | +3.5 | [-2.8, +11.6] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | -8.8 | [-15.0, -1.0] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +0.3 | [-3.9, +5.0] | nein |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +13.6 | [+8.5, +19.6] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +10.6 | [+4.6, +17.9] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | -1.7 | [-7.4, +4.0] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | +13.3 | [+8.1, +19.0] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | +10.3 | [+5.0, +16.5] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | -2.0 | [-7.5, +3.5] | nein |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | -3.0 | [-7.6, +0.8] | nein |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | -15.3 | [-22.0, -9.1] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -12.3 | [-17.3, -7.1] | ja |

## Paarweise Differenzen, ganze Pipeline: Recall infiziert

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -14.4 | [-20.5, -8.3] | ja |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | -5.3 | [-10.1, -0.6] | ja |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | +15.9 | [+6.0, +25.9] | ja |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | +14.4 | [+3.8, +24.6] | ja |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | -12.2 | [-19.7, -4.7] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +9.1 | [+5.0, +13.0] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +30.3 | [+23.8, +37.4] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +28.7 | [+22.1, +35.8] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | +2.2 | [-1.3, +6.0] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | +21.2 | [+13.2, +30.0] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | +19.7 | [+11.2, +28.3] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | -6.9 | [-12.3, -1.1] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | -1.6 | [-3.1, +0.0] | nein |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | -28.1 | [-35.0, -21.3] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -26.6 | [-33.3, -20.1] | ja |

## Recall infizierter Zellen (Lokalisierung), 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg | 81.9 | [75.3, 88.4] |
| yolo:cell_pretrained_Model1 | 94.1 | [90.4, 97.2] |
| yolo:cell_scratch_Model2 | 86.6 | [82.1, 91.1] |
| yolo:stage_e2e_Model3 | 63.1 | [55.9, 70.2] |

## Recall infiziert, ganze Pipeline, 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg+cnn | 75.6 | [69.2, 81.7] |
| yolo:cell_pretrained_Model1+cnn | 90.0 | [85.9, 93.7] |
| yolo:cell_scratch_Model2+cnn | 80.9 | [75.8, 86.0] |
| yolo:stage_e2e_Model3+cnn | 59.7 | [51.7, 67.1] |
| yolo:stage_e2e_Model3 e2e | 61.3 | [53.9, 68.2] |
| yolo:stage_e2e_Model3 e2e-pc | 87.8 | [83.9, 91.5] |
