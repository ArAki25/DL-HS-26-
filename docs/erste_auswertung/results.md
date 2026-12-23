# Zell-Klassifikation: Ergebnisse

Klassifikation auf den annotierten Boxen (ohne Segmentierungsfehler). Werte in %. 95 %-CI aus Bootstrap über Bilder. Schwellen (Ausstrich-Ebene) auf val gewählt.

## Zell-Ebene, val

| Run | Param. | Macro-F1 vorh. [95 %-CI] | Bal. Acc. | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte | Recall inf. [95 %-CI] | Prec. inf. | PR-AUC inf. | Sens@99 %Spez | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18_pre | 11.18 M | 83.2 [78.6, 87.1] | 81.5 | 99.8 | 100.0 | 70.9 | 89.7 | 64.0 | 75.0 | 95.3 [92.8, 97.5] | 93.0 | 98.5 | 98.4 | 0.2 |
| mobilenet_pre | 1.52 M | 75.6 [69.5, 80.7] | 78.6 | 99.7 | 90.9 | 61.2 | 86.1 | 58.6 | 57.1 | 95.9 [93.1, 98.1] | 85.3 | 97.5 | 97.8 | 0.3 |
| mobilenet_pre_kd | 1.52 M | 77.7 [71.9, 82.5] | 78.6 | 99.8 | 90.9 | 62.3 | 86.1 | 57.1 | 70.0 | 95.3 [92.5, 97.6] | 88.7 | 98.0 | 98.4 | 0.3 |
| simplecnn_scratch | 1.17 M | 81.1 [76.0, 85.0] | 86.2 | 99.7 | 94.1 | 56.6 | 89.7 | 66.7 | 80.0 | 97.5 [95.8, 99.1] | 85.2 | 97.4 | 98.4 | 0.4 |
| resnet18_pre_augbasic | 11.18 M | 80.9 [76.6, 84.6] | 82.1 | 99.8 | 100.0 | 66.7 | 87.0 | 65.5 | 66.7 | 96.6 [94.2, 98.4] | 90.1 | 98.8 | 98.8 | 0.2 |
| resnet18_pre_augnone | 11.18 M | 78.0 [72.5, 82.7] | 74.2 | 99.9 | 93.3 | 65.9 | 85.6 | 58.2 | 64.9 | 95.9 [93.7, 97.9] | 93.6 | 97.8 | 98.8 | 0.4 |

## Zell-Ebene, test

| Run | Param. | Macro-F1 vorh. [95 %-CI] | Bal. Acc. | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte | Recall inf. [95 %-CI] | Prec. inf. | PR-AUC inf. | Sens@99 %Spez | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18_pre | 11.18 M | 55.2 [47.1, 64.3] | 53.1 | 99.3 | n/a | 71.8 | 64.8 | 25.0 | 15.4 | 87.1 [82.6, 91.2] | 86.8 | 94.1 | 90.8 | 0.5 |
| mobilenet_pre | 1.52 M | 60.2 [51.3, 67.6] | 65.1 | 98.5 | n/a | 60.8 | 60.6 | 54.5 | 26.7 | 96.7 [94.4, 98.7] | 65.3 | 94.4 | 90.4 | 2.2 |
| mobilenet_pre_kd | 1.52 M | 54.0 [45.0, 62.9] | 56.2 | 98.9 | n/a | 66.3 | 60.7 | 28.6 | 15.4 | 96.0 [93.4, 98.3] | 72.6 | 95.5 | 92.7 | 0.5 |
| simplecnn_scratch | 1.17 M | 48.8 [43.9, 53.7] | 51.1 | 99.4 | n/a | 71.1 | 58.0 | 15.4 | 0.0 | 97.4 [95.3, 99.3] | 83.3 | 96.4 | 97.0 | 1.5 |
| resnet18_pre_augbasic | 11.18 M | 55.7 [46.6, 64.7] | 58.4 | 98.2 | n/a | 57.7 | 65.5 | 28.6 | 28.6 | 98.0 [96.4, 99.4] | 60.1 | 95.4 | 92.4 | 0.7 |
| resnet18_pre_augnone | 11.18 M | 47.6 [40.5, 54.6] | 48.0 | 99.2 | n/a | 46.7 | 52.0 | 27.0 | 13.3 | 70.3 [65.1, 75.6] | 98.6 | 94.4 | 91.4 | 1.8 |

## Domain Shift: Lücke val → test

| Run | Augmentation | Macro-F1 val | Macro-F1 test | Δ | PR-AUC inf. val | PR-AUC inf. test | Δ |
|---|---|---|---|---|---|---|---|
| resnet18_pre | domain | 83.2 | 55.2 | -28.0 | 98.5 | 94.1 | -4.4 |
| mobilenet_pre | domain | 75.6 | 60.2 | -15.4 | 97.5 | 94.4 | -3.2 |
| mobilenet_pre_kd | domain | 77.7 | 54.0 | -23.7 | 98.0 | 95.5 | -2.5 |
| simplecnn_scratch | domain | 81.1 | 48.8 | -32.4 | 97.4 | 96.4 | -1.0 |
| resnet18_pre_augbasic | basic | 80.9 | 55.7 | -25.2 | 98.8 | 95.4 | -3.4 |
| resnet18_pre_augnone | none | 78.0 | 47.6 | -30.3 | 97.8 | 94.4 | -3.4 |

## Ausstrich-Ebene (MIL über Zellvorhersagen, ohne eigenes Netz)

| Run | Split | AUC | Sensitivität | Spezifität | Parasitämie-MAE (pp) | Bias (pp) | Stadien vorhanden, Macro-F1 |
|---|---|---|---|---|---|---|---|
| resnet18_pre | val | 97.5 | 90.1 | 96.1 | 0.40 | +0.03 | 77.7 |
| resnet18_pre | test | 99.7 | 70.4 | 100.0 | 1.04 | -0.18 | 52.0 |
| mobilenet_pre | val | 96.5 | 90.1 | 98.0 | 0.61 | +0.34 | 69.3 |
| mobilenet_pre | test | 100.0 | 89.6 | 100.0 | 2.62 | +2.25 | 63.6 |
| mobilenet_pre_kd | val | 96.8 | 90.1 | 98.0 | 0.55 | +0.24 | 72.3 |
| mobilenet_pre_kd | test | 100.0 | 90.4 | 100.0 | 1.86 | +1.42 | 52.3 |
| simplecnn_scratch | val | 96.2 | 92.4 | 96.1 | 0.59 | +0.42 | 76.0 |
| simplecnn_scratch | test | 100.0 | 67.8 | 100.0 | 1.02 | +0.90 | 43.1 |
| resnet18_pre_augbasic | val | 97.6 | 90.8 | 98.0 | 0.46 | +0.16 | 74.5 |
| resnet18_pre_augbasic | test | 99.5 | 90.4 | 100.0 | 2.90 | +2.70 | 56.4 |
| resnet18_pre_augnone | val | 96.8 | 92.4 | 94.1 | 0.34 | +0.04 | 67.0 |
| resnet18_pre_augnone | test | 98.4 | 75.7 | 100.0 | 1.64 | -1.59 | 46.4 |
