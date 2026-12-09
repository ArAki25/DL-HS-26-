# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 77.4 | 80.6 | 79.0 [76.7, 81.2] | Baseline | 72.5 | 18.0 | – | 321 |
| yolo:20261204-1035_cell_yolo26n_scratch | 87.5 | 96.1 | 91.6 [91.2, 92.1] | +12.7 [+10.7, +14.6] | 86.9 | 12.5 | 95.1 | 220 |
