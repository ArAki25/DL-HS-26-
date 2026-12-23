# Ergebnisse zum Nachprüfen

Hier steht, woher jede Zahl im [Notebook](../../notebooks/DL_HS26_Malaria_Dokumentation.ipynb) kommt und wie man sie nachrechnen kann.

## Dateien in diesem Ordner

| Datei | Inhalt |
|---|---|
| [uebersicht.csv](uebersicht.csv) | eine Zeile pro CNN-Lauf: Seed, Parameter, Trainingszellen, Macro-F1, Recall infizierter Zellen und F1 pro Stadium |
| [cnn_laeufe.json](cnn_laeufe.json) | die 11 Läufe aus Google Colab: genauer Befehl, Verlauf pro Epoche, Kennzahlen und Konfusionsmatrix |
| [aufteilung.csv](aufteilung.csv) | welches der 1'328 Bilder in Training, Validierung oder Test ist |

`macro_f1` in der Übersicht ist der Durchschnitt über die Klassen, die im Set vorkommen. Im Test fehlen die Leukozyten. `recall_infiziert` zählt eine infizierte Zelle als erkannt, wenn das Modell irgendein Stadium vorhersagt, auch wenn es das falsche ist.

## Woher kommt welche Zahl?

| Abschnitt im Notebook | Was | Ergebnis-Dateien | Befehl |
|---|---|---|---|
| 1, 2.3 | Datensatzanalyse, Split-Vergleich | [docs/datenanalyse/](../datenanalyse) | `python scripts/analyze_dataset.py` |
| 8.1, 8.2 | Zellen finden: Otsu + Watershed und YOLO | [runs/compare/](../../runs/compare), [yolo_val_results.md](../yolo_val_results.md) | `python scripts/compare_detection.py` |
| 8.4 | SimpleCNN, ResNet-18, MobileNetV3-Small | `cnn_laeufe.json` (`final_*`) | `scripts/train.py` und `scripts/evaluate.py`, die genauen Befehle stehen in der Datei |
| 8.5 | Unsere erste Auswertung mit kurzem Training | [docs/erste_auswertung/](../erste_auswertung/README.md) | Befehle am Ende von [bericht.md](../erste_auswertung/bericht.md) |
| 9 | Parameterstudie | `cnn_laeufe.json` (`ablation_*`) | ebenso |
| 9.1 | Architektur, Wiederholung mit drei Seeds | [docs/architekturstudie/ergebnisse.json](../architekturstudie/ergebnisse.json) | `python scripts/architecture_study.py` |

Die Originalausgaben der Colab-Läufe stehen in [colab_cnn_training.ipynb](../../notebooks/colab_cnn_training.ipynb). `python scripts/collect_results.py` liest sie von dort und erstellt die Dateien in diesem Ordner.

## Selbst nachprüfen

- **Ohne Daten und ohne GPU:** `python -m pytest tests` rechnet für jeden CNN-Lauf die Kennzahlen aus der Konfusionsmatrix nach und prüft, ob im Notebook dieselben Zahlen stehen wie in den Ausgaben der Läufe.
- **Mit Daten:** herunterladen und vorbereiten wie im [README](../../README.md) beschrieben, danach die Befehle aus der Tabelle ausführen. Neu trainierte Modelle treffen die Werte nicht exakt, weil nicht jede Rechnung auf der GPU genau gleich abläuft.

## Was nicht im Repository liegt

- **Bilder:** Der Datensatz BBBC041 ist mit rund 2.2 GB zu gross für GitHub. Er ist öffentlich, und `scripts/download_data.py` lädt ihn herunter. Welches Bild wir wofür benutzt haben, steht in `aufteilung.csv`.
- **Gewichte aller Versuche:** Im Repo liegen nur Gewichte finaler Modelle, siehe [runs/README.md](../../runs/README.md).
