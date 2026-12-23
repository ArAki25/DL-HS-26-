# Gepaarte Modellvergleiche

Differenz A − B in Prozentpunkten, 95 %-CI aus gepaartem Bootstrap über Bilder (1000 Ziehungen). ✓ = CI schliesst 0 aus.

## val

| Vergleich | A − B | Δ Macro-F1 | Δ PR-AUC inf. | Δ Recall inf. |
|---|---|---|---|---|
| Knowledge Distillation (Student mit vs. ohne Teacher) | mobilenet_pre_kd vs mobilenet_pre | +2.1 [-1.0, +5.6] | +0.4 [+0.0, +0.9] ✓ | -0.6 [-2.2, +0.8] |
| Kapazität: Teacher vs. destillierter Student | resnet18_pre vs mobilenet_pre_kd | +5.5 [+0.9, +10.5] ✓ | +0.6 [-0.1, +1.6] | +0.0 [-2.3, +2.4] |
| Transfer Learning vs. CNN von Grund auf | resnet18_pre vs simplecnn_scratch | +2.1 [-2.7, +7.2] | +1.1 [+0.2, +2.3] ✓ | -2.2 [-4.4, -0.3] ✓ |
| Augmentation: domain vs. basic | resnet18_pre vs resnet18_pre_augbasic | +2.3 [-0.7, +5.5] | -0.2 [-0.7, +0.3] | -1.2 [-2.8, +0.0] |
| Augmentation: domain vs. keine | resnet18_pre vs resnet18_pre_augnone | +5.3 [-0.1, +11.0] | +0.7 [-0.1, +1.8] | -0.6 [-3.0, +1.4] |
| Augmentation: basic vs. keine | resnet18_pre_augbasic vs resnet18_pre_augnone | +3.0 [-2.3, +8.3] | +0.9 [+0.2, +1.9] ✓ | +0.6 [-0.9, +2.1] |

## test

| Vergleich | A − B | Δ Macro-F1 | Δ PR-AUC inf. | Δ Recall inf. |
|---|---|---|---|---|
| Knowledge Distillation (Student mit vs. ohne Teacher) | mobilenet_pre_kd vs mobilenet_pre | -6.2 [-14.0, +2.3] | +1.1 [+0.3, +1.9] ✓ | -0.7 [-3.1, +1.7] |
| Kapazität: Teacher vs. destillierter Student | resnet18_pre vs mobilenet_pre_kd | +1.3 [-1.1, +3.4] | -1.3 [-3.2, +0.4] | -8.9 [-13.0, -4.7] ✓ |
| Transfer Learning vs. CNN von Grund auf | resnet18_pre vs simplecnn_scratch | +6.5 [-3.7, +17.0] | -2.2 [-4.6, +0.0] | -10.2 [-14.5, -6.2] ✓ |
| Augmentation: domain vs. basic | resnet18_pre vs resnet18_pre_augbasic | -0.5 [-5.4, +3.9] | -1.2 [-2.7, +0.4] | -10.9 [-15.0, -7.0] ✓ |
| Augmentation: domain vs. keine | resnet18_pre vs resnet18_pre_augnone | +7.6 [+0.5, +16.0] ✓ | -0.3 [-2.7, +2.1] | +16.8 [+11.1, +22.9] ✓ |
| Augmentation: basic vs. keine | resnet18_pre_augbasic vs resnet18_pre_augnone | +8.1 [-1.4, +17.8] | +0.9 [-1.1, +3.1] | +27.7 [+21.8, +33.4] ✓ |

## Label Shift auf test (EM-Prior-Anpassung, ohne Test-Labels)

| Run | Ring-Anteil inf. geschätzt / wahr | Infiziert-Anteil geschätzt / wahr | Macro-F1 vorher → nachher | Δ [95 %-CI] | Recall inf. vorher → nachher |
|---|---|---|---|---|---|
| mobilenet_pre | 100 % / 56 % | 54.3 % / 5.1 % | 60.2 → 23.2 | -37.1 [-44.7, -28.2] ✓ | 96.7 → 100.0 |
| mobilenet_pre_kd | 90 % / 56 % | 22.4 % / 5.1 % | 54.0 → 39.6 | -14.4 [-23.5, -7.1] ✓ | 96.0 → 100.0 |
| resnet18_pre | 93 % / 56 % | 16.5 % / 5.1 % | 55.2 → 42.7 | -12.5 [-19.0, -7.3] ✓ | 87.1 → 97.4 |
| resnet18_pre_augbasic | 97 % / 56 % | 40.9 % / 5.1 % | 55.7 → 35.4 | -20.3 [-26.3, -13.7] ✓ | 98.0 → 100.0 |
| resnet18_pre_augnone | 58 % / 56 % | 5.3 % / 5.1 % | 47.6 → 47.9 | +0.3 [-5.6, +4.6] | 70.3 → 81.5 |
| simplecnn_scratch | 100 % / 56 % | 52.2 % / 5.1 % | 48.8 → 20.7 | -28.0 [-32.4, -22.7] ✓ | 97.4 → 100.0 |
