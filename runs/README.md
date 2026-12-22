# Finale Modelle und Auswertungen

| Ordner | Inhalt |
|---|---|
| `yolo/cell_pretrained_Model1/` | YOLO26n, findet Zellen, auf COCO vortrainiert |
| `yolo/cell_scratch_Model2/` | YOLO26n, findet Zellen, ohne Vortraining |
| `yolo/stage_e2e_Model3/` | YOLO26n, findet Zellen und bestimmt das Stadium |
| `compare/val/`, `compare/test/` | Vergleich Otsu + Watershed gegen YOLO (`scripts/compare_detection.py`), Wiederholung auf einem zweiten Rechner. Die Tabellen im Notebook stammen vom ersten Lauf, Unterschiede siehe [docs/yolo_val_results.md](../docs/yolo_val_results.md) |
| `compare/val_iou030/`, `compare/val_iou075/` | derselbe Vergleich mit lockerer und strenger Grenze für die Überdeckung der Boxen |

Die YOLO-Gewichte haben wir mit Ultralytics (AGPL-3.0) trainiert. `yolo_meta.json` enthält die Vorverarbeitung, die zu den Gewichten gehört. Die Dateien wurden nachträglich aus den Trainingseinstellungen erstellt.

Eigene Trainingsläufe landen auch in `runs/`, bleiben aber lokal (siehe `.gitignore`).
