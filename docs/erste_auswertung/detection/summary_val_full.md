# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 77.4 | 80.7 | 79.0 [76.7, 81.2] | Baseline | 72.8 | 18.0 | – | 242 |
| yolo:cell_pretrained_Model1 | 86.3 | 95.8 | 90.8 [90.3, 91.4] | +11.8 [+10.0, +13.8] | 93.8 | 13.0 | 92.4 | 175 |
| yolo:cell_scratch_Model2 | 87.6 | 96.0 | 91.6 [91.2, 92.1] | +12.7 [+10.7, +14.6] | 86.2 | 12.1 | 95.1 | 169 |
| yolo:stage_e2e_Model3 | 87.3 | 96.1 | 91.5 [91.0, 92.0] | +12.5 [+10.5, +14.5] | 62.8 | 11.2 | 93.7 | 164 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seg+cnn | 64.8 [58.7, 70.6] | Baseline | 66.3 | 67.8 | 1.18 | 93.9 | 79.0 | 74.3 | 62.3 | 56.1 | 53.8 | 63.4 |
| yolo:cell_pretrained_Model1+cnn | 75.3 [69.8, 79.9] | +10.5 [+5.1, +16.1] | 88.8 | 90.0 | 0.76 | 94.7 | 90.6 | 82.8 | 68.4 | 82.6 | 57.7 | 70.0 |
| yolo:cell_scratch_Model2+cnn | 75.1 [69.7, 79.3] | +10.2 [+4.6, +16.0] | 85.3 | 80.9 | 0.91 | 91.6 | 91.5 | 90.3 | 69.9 | 77.9 | 57.1 | 63.6 |
| yolo:stage_e2e_Model3+cnn | 61.8 [55.5, 66.6] | -3.1 [-10.7, +4.1] | 72.1 | 59.7 | 1.52 | 61.1 | 91.7 | 89.7 | 68.6 | 73.6 | 12.5 | 34.5 |
| yolo:stage_e2e_Model3 e2e | 64.8 [58.1, 69.7] | -0.1 [-8.6, +7.3] | 75.0 | 61.3 | 1.39 | 64.1 | 91.8 | 89.7 | 68.1 | 73.6 | 18.8 | 46.7 |
| yolo:stage_e2e_Model3 e2e-pc | 77.0 [71.0, 81.5] | +12.1 [+4.5, +19.4] | 89.9 | 90.0 | 0.67 | 91.6 | 91.9 | 93.3 | 68.2 | 84.1 | 57.6 | 66.7 |

## Paarweise Differenzen, Lokalisierungs-F1

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -11.8 | [-13.8, -10.0] | ja |
| seg vs yolo:cell_scratch_Model2 | -12.7 | [-14.6, -10.7] | ja |
| seg vs yolo:stage_e2e_Model3 | -12.5 | [-14.5, -10.5] | ja |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | -0.8 | [-1.1, -0.5] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | -0.7 | [-0.9, -0.4] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | +0.2 | [-0.1, +0.4] | nein |

## Paarweise Differenzen, Recall infizierter Zellen (Lokalisierung)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -20.9 | [-28.0, -13.8] | ja |
| seg vs yolo:cell_scratch_Model2 | -13.4 | [-18.9, -8.0] | ja |
| seg vs yolo:stage_e2e_Model3 | +10.0 | [-1.4, +21.5] | nein |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | +7.5 | [+3.4, +11.6] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | +30.9 | [+24.2, +38.1] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | +23.4 | [+15.1, +32.3] | ja |

## Paarweise Differenzen, ganze Pipeline: Macro-F1 (vorh.)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -10.5 | [-16.1, -5.1] | ja |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | -10.2 | [-16.0, -4.6] | ja |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | +3.1 | [-4.1, +10.7] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | +0.1 | [-7.3, +8.6] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | -12.1 | [-19.4, -4.5] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +0.3 | [-3.9, +4.6] | nein |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +13.6 | [+8.1, +19.7] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +10.6 | [+4.2, +17.8] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | -1.6 | [-7.6, +4.5] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | +13.3 | [+8.1, +19.0] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | +10.3 | [+4.9, +16.9] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | -1.9 | [-7.0, +3.4] | nein |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | -3.0 | [-7.2, +0.7] | nein |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | -15.2 | [-21.5, -9.4] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -12.2 | [-17.5, -7.4] | ja |

## Paarweise Differenzen, ganze Pipeline: Recall infiziert

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -22.2 | [-29.5, -15.1] | ja |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | -13.1 | [-19.1, -7.6] | ja |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | +8.1 | [-3.1, +19.5] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | +6.6 | [-4.6, +17.9] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | -22.2 | [-29.9, -14.2] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +9.1 | [+5.2, +13.1] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +30.3 | [+23.7, +37.4] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +28.7 | [+22.1, +36.0] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | +0.0 | [-3.4, +3.2] | nein |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | +21.2 | [+13.0, +30.0] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | +19.7 | [+11.3, +28.5] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | -9.1 | [-13.9, -4.3] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | -1.6 | [-3.3, +0.0] | nein |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | -30.3 | [-37.3, -24.1] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -28.7 | [-35.7, -22.5] | ja |

## Recall infizierter Zellen (Lokalisierung), 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg | 72.8 | [65.1, 80.3] |
| yolo:cell_pretrained_Model1 | 93.8 | [89.8, 97.0] |
| yolo:cell_scratch_Model2 | 86.2 | [81.4, 90.8] |
| yolo:stage_e2e_Model3 | 62.8 | [55.7, 69.8] |

## Recall infiziert, ganze Pipeline, 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg+cnn | 67.8 | [60.5, 75.1] |
| yolo:cell_pretrained_Model1+cnn | 90.0 | [85.8, 93.7] |
| yolo:cell_scratch_Model2+cnn | 80.9 | [75.8, 85.9] |
| yolo:stage_e2e_Model3+cnn | 59.7 | [51.9, 66.8] |
| yolo:stage_e2e_Model3 e2e | 61.3 | [53.8, 68.1] |
| yolo:stage_e2e_Model3 e2e-pc | 90.0 | [86.5, 93.3] |
