# Segmentierung vs. YOLO, Split `val`

Werte in %, 95 %-CI aus paired Bootstrap über Bilder. Δ = Differenz zur Hauptpipeline (`seg` bzw. `seg+cnn`).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg | 77.4 | 80.6 | 79.0 [76.7, 81.2] | Baseline | 72.5 | 18.0 | – | 331 |
| yolo:20261203-1322_cell_yolo26n | 86.4 | 95.9 | 90.9 [90.4, 91.4] | +11.9 [+10.0, +13.9] | 93.8 | 13.0 | 92.5 | 221 |
