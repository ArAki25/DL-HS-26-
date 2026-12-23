# Segmentierung vs. YOLO, Split `test`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 74.1 | 72.9 | 73.5 [70.3, 76.5] | Baseline | 73.3 | 28.1 | – | 333 |
| yolo:cell_pretrained_Model1 | 91.6 | 86.5 | 89.0 [87.6, 90.3] | +15.5 [+13.4, +17.7] | 88.4 | 10.1 | 92.1 | 201 |
| yolo:cell_scratch_Model2 | 93.1 | 87.0 | 89.9 [88.4, 91.4] | +16.5 [+14.4, +18.5] | 83.8 | 10.3 | 93.2 | 194 |
| yolo:stage_e2e_Model3 | 92.3 | 90.8 | 91.5 [90.8, 92.3] | +18.1 [+15.4, +21.0] | 54.8 | 7.7 | 94.2 | 195 |

## Ganze Pipeline (Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 (vorh.) [95 %-CI] | Δ Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seg+cnn | 40.5 [34.4, 47.1] | Baseline | 65.2 | 65.7 | 2.13 | 91.3 | 73.0 | 0.0 | 61.9 | 42.5 | 25.0 | 0.0 |
| yolo:cell_pretrained_Model1+cnn | 42.6 [40.0, 45.2] | +2.2 [-4.5, +8.2] | 76.0 | 78.9 | 2.15 | 92.2 | 88.7 | 0.0 | 63.2 | 61.3 | 0.0 | 0.0 |
| yolo:cell_scratch_Model2+cnn | 42.1 [39.8, 44.3] | +1.6 [-5.1, +7.6] | 72.2 | 73.3 | 2.33 | 91.3 | 89.8 | 0.0 | 63.8 | 56.7 | 0.0 | 0.0 |
| yolo:stage_e2e_Model3+cnn | 34.7 [32.0, 37.2] | -5.8 [-12.7, +0.4] | 52.3 | 45.2 | 2.92 | 74.8 | 92.2 | 0.0 | 52.8 | 28.4 | 0.0 | 0.0 |
| yolo:stage_e2e_Model3 e2e | 25.9 [23.6, 28.2] | -14.5 [-21.5, -8.2] | 26.0 | 15.2 | 4.82 | 37.4 | 91.5 | 0.0 | 17.2 | 21.1 | 0.0 | 0.0 |
| yolo:stage_e2e_Model3 e2e-pc | 28.9 [26.7, 31.0] | -11.6 [-18.3, -5.5] | 37.7 | 23.8 | 4.35 | 50.4 | 90.8 | 0.0 | 5.6 | 48.3 | 0.0 | 0.0 |

## Paarweise Differenzen, Lokalisierungs-F1

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -15.5 | [-17.7, -13.4] | ja |
| seg vs yolo:cell_scratch_Model2 | -16.5 | [-18.5, -14.4] | ja |
| seg vs yolo:stage_e2e_Model3 | -18.1 | [-21.0, -15.4] | ja |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | -0.9 | [-1.4, -0.3] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | -2.5 | [-3.5, -1.6] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | -1.6 | [-2.9, -0.5] | ja |

## Paarweise Differenzen, Recall infizierter Zellen (Lokalisierung)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg vs yolo:cell_pretrained_Model1 | -15.2 | [-21.4, -9.5] | ja |
| seg vs yolo:cell_scratch_Model2 | -10.6 | [-16.8, -5.0] | ja |
| seg vs yolo:stage_e2e_Model3 | +18.5 | [+10.7, +26.3] | ja |
| yolo:cell_pretrained_Model1 vs yolo:cell_scratch_Model2 | +4.6 | [+1.1, +8.0] | ja |
| yolo:cell_pretrained_Model1 vs yolo:stage_e2e_Model3 | +33.7 | [+27.4, +40.4] | ja |
| yolo:cell_scratch_Model2 vs yolo:stage_e2e_Model3 | +29.0 | [+22.3, +36.0] | ja |

## Paarweise Differenzen, ganze Pipeline: Macro-F1 (vorh.)

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -2.2 | [-8.2, +4.5] | nein |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | -1.6 | [-7.6, +5.1] | nein |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | +5.8 | [-0.4, +12.7] | nein |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | +14.5 | [+8.2, +21.5] | ja |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | +11.6 | [+5.5, +18.3] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +0.6 | [-0.7, +1.8] | nein |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +8.0 | [+5.8, +10.3] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +16.7 | [+13.5, +19.7] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | +13.7 | [+11.0, +16.3] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | +7.4 | [+5.2, +9.7] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | +16.1 | [+13.1, +19.0] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | +13.1 | [+10.5, +15.8] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | +8.7 | [+6.1, +11.3] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | +5.7 | [+3.1, +8.5] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -3.0 | [-5.2, -0.7] | ja |

## Paarweise Differenzen, ganze Pipeline: Recall infiziert

Δ = a − b in Prozentpunkten. Belegt nur, wenn das 95 %-CI die 0 ausschliesst.

| a vs b | Δ | 95 %-CI | belegt |
|---|---|---|---|
| seg+cnn vs yolo:cell_pretrained_Model1+cnn | -13.2 | [-19.1, -7.3] | ja |
| seg+cnn vs yolo:cell_scratch_Model2+cnn | -7.6 | [-13.5, -2.3] | ja |
| seg+cnn vs yolo:stage_e2e_Model3+cnn | +20.5 | [+12.9, +28.3] | ja |
| seg+cnn vs yolo:stage_e2e_Model3 e2e | +50.5 | [+41.7, +58.6] | ja |
| seg+cnn vs yolo:stage_e2e_Model3 e2e-pc | +41.9 | [+32.9, +50.0] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:cell_scratch_Model2+cnn | +5.6 | [+2.0, +9.0] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3+cnn | +33.7 | [+27.4, +40.3] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e | +63.7 | [+56.6, +70.6] | ja |
| yolo:cell_pretrained_Model1+cnn vs yolo:stage_e2e_Model3 e2e-pc | +55.1 | [+47.5, +62.3] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3+cnn | +28.1 | [+21.6, +34.5] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e | +58.1 | [+50.5, +65.3] | ja |
| yolo:cell_scratch_Model2+cnn vs yolo:stage_e2e_Model3 e2e-pc | +49.5 | [+41.4, +57.1] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e | +30.0 | [+22.6, +37.5] | ja |
| yolo:stage_e2e_Model3+cnn vs yolo:stage_e2e_Model3 e2e-pc | +21.5 | [+11.6, +30.7] | ja |
| yolo:stage_e2e_Model3 e2e vs yolo:stage_e2e_Model3 e2e-pc | -8.6 | [-13.8, -3.9] | ja |

## Recall infizierter Zellen (Lokalisierung), 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg | 73.3 | [65.7, 80.2] |
| yolo:cell_pretrained_Model1 | 88.4 | [84.1, 92.8] |
| yolo:cell_scratch_Model2 | 83.8 | [78.8, 88.6] |
| yolo:stage_e2e_Model3 | 54.8 | [47.9, 61.3] |

## Recall infiziert, ganze Pipeline, 95 %-CI

| Pipeline | Wert | 95 %-CI |
|---|---|---|
| seg+cnn | 65.7 | [58.1, 72.9] |
| yolo:cell_pretrained_Model1+cnn | 78.9 | [73.3, 84.5] |
| yolo:cell_scratch_Model2+cnn | 73.3 | [67.5, 79.1] |
| yolo:stage_e2e_Model3+cnn | 45.2 | [38.2, 51.8] |
| yolo:stage_e2e_Model3 e2e | 15.2 | [11.1, 19.6] |
| yolo:stage_e2e_Model3 e2e-pc | 23.8 | [18.8, 29.5] |
