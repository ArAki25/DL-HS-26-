# Malaria-Diagnose aus Blutausstrichen (P. vivax)

Deep-Learning-Projekt im Modul Deep Learning, FHNW, BSc Business Artificial Intelligence, Herbstsemester 2026.

## Abgabe: hier anfangen

**Die ganze Arbeit steht im Notebook [notebooks/DL_HS26_Malaria_Dokumentation.ipynb](notebooks/DL_HS26_Malaria_Dokumentation.ipynb).** Alle Ergebnisse und Grafiken sind darin gespeichert, man muss nichts ausführen.

| Bewertungskriterium | Wo im Notebook | Code |
|---|---|---|
| 1 Datensatzanalyse | Abschnitt 1 | [scripts/analyze_dataset.py](scripts/analyze_dataset.py) |
| 2 Datenaufbereitung und Splitting | Abschnitt 2 | [src/data.py](src/data.py), [src/stain.py](src/stain.py) |
| 3 Metriken, Ablauf der Auswertung, Übersicht aller Tests | Abschnitt 3 | [src/engine.py](src/engine.py), [src/detection_eval.py](src/detection_eval.py) |
| 4 Data Augmentation | Abschnitt 4 | [src/augment.py](src/augment.py) |
| 5 Lossfunktion | Abschnitt 5 | [scripts/train.py](scripts/train.py) |
| 6 Baseline-Netzwerke | Abschnitt 6 | [src/models.py](src/models.py) |
| 7 Eigenes Modell | Abschnitte 7 und 9.1 | [src/models.py](src/models.py), [scripts/architecture_study.py](scripts/architecture_study.py) |
| 8 Performance und Vergleich | Abschnitt 8 | [Training in Colab](notebooks/colab_cnn_training.ipynb) |
| 9 Parameterstudien | Abschnitt 9 | [Training in Colab](notebooks/colab_cnn_training.ipynb), [scripts/architecture_study.py](scripts/architecture_study.py) |
| 10 Fehleranalyse | Abschnitt 10 | im Notebook |
| 11 Bonus: Grad-CAM | Abschnitt 11 | im Notebook |

Die wichtigsten Ergebnisse und Grenzen stehen kurz im Fazit (Abschnitt 12).

**Ergebnisse nachprüfen:** [docs/ergebnisse/](docs/ergebnisse/README.md) zeigt für jede Auswertung, aus welcher Datei und welchem Befehl sie kommt. Dort liegen auch alle CNN-Läufe mit Konfusionsmatrix und die Aufteilung der Bilder.

## Worum geht es?

Malaria wird oft unter dem Mikroskop erkannt. Eine Fachperson sucht dabei in einem gefärbten Blutausstrich nach Parasiten. Das braucht Zeit und Erfahrung, und nicht überall gibt es genug Fachpersonal.

Unser Ziel: Ein Programm soll auf Mikroskopbildern die infizierten Blutzellen finden und erkennen, in welchem Stadium der Parasit ist.

So gehen wir vor:
1. **Zellen finden:** mit klassischer Bildverarbeitung (Otsu + Watershed). Zum Vergleich testen wir auch YOLO.
2. **Zellen einordnen:** Ein CNN bestimmt für jede Zelle, ob sie gesund ist und in welchem Stadium der Parasit ist. Unser eigenes CNN (`SimpleCNN`) vergleichen wir mit zwei vortrainierten Modellen (`ResNet-18` und `MobileNetV3-Small`).

Was schwierig ist:
- Über 95 % der Zellen sind gesund. Von manchen Stadien gibt es nur wenige Beispiele.
- Die Testbilder kommen von einer anderen Kamera. Sie haben andere Farben und eine andere Grösse.

## Daten

Wir benutzen den Datensatz [BBBC041](https://bbbc.broadinstitute.org/bbbc041) (auf Kaggle: [P. vivax (malaria) infected human blood smears](https://www.kaggle.com/datasets/orvile/p-vivax-malaria-infected-human-blood-smears), Lizenz CC BY-NC-SA 3.0). Er enthält 1'328 Mikroskopbilder mit rund 86'000 markierten Zellen. Zu jeder Zelle gibt es eine Box und eine Klasse:

| Klasse | Bedeutung |
|---|---|
| `rbc` | gesundes rotes Blutkörperchen |
| `leukocyte` | weisses Blutkörperchen |
| `ring`, `trophozoite`, `schizont`, `gametocyte` | infizierte Zelle, je nach Stadium des Parasiten |
| `difficult` | unklare Zelle, lassen wir weg |

## Team

| Name | Aufgaben |
|---|---|
| Janarthanan Ragunathan | Projektaufbau, Training und Auswertung der CNNs in Google Colab, Dokumentation |
| Akishan Arichchandran | Datenaufbereitung, Trainings-Setup, Parameterstudie |
| Sibirnan Gnaneswaran | YOLO: Training und Vergleich mit der Segmentierung |
| Eufrat Özmen | Fehleranalyse und Grad-CAM |

## Ergebnisse

Das Training der CNNs in Google Colab steht in [notebooks/colab_cnn_training.ipynb](notebooks/colab_cnn_training.ipynb).

| | Validierung | Test (andere Kamera) |
|---|---|---|
| `SimpleCNN`, Macro-F1 (Test ohne Leukozyten) | 0.851 | 0.651 |
| `SimpleCNN`, erkannte infizierte Zellen | 96.6 % | 85.1 % |
| Zellen finden, F1 mit Otsu + Watershed | 87.3 % | 81.3 % |
| Zellen finden, F1 mit YOLO `cell` | 98.9 % | 95.8 % |

Auf der Validierung funktioniert das CNN gut. Im Test sinken die Werte, weil die Bilder von einer anderen Kamera kommen. YOLO findet die Zellen deutlich besser als die Segmentierung. Die Werte des CNN gelten für Zellen, die nach den Annotationen ausgeschnitten wurden.

## Installation

Das muss man nur einmal pro Computer machen.

```bash
git clone https://github.com/ArAki25/DL-HS-26-.git
cd DL-HS-26-

# 1. Python-Umgebung erstellen und Pakete installieren
bash scripts/setup_venv.sh            # Mac / Linux
# Windows: powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1

# 2. Umgebung aktivieren (bei jedem Arbeiten neu)
source .venv/bin/activate             # Windows: .\.venv\Scripts\Activate.ps1

# 3. Kaggle-Zugang eintragen und Daten herunterladen (ca. 2.3 GB)
cp .env.example .env                  # Windows: copy .env.example .env
python scripts/download_data.py

# 4. Bilder vorbereiten und Zellen ausschneiden (dauert ca. 10 bis 20 Minuten)
python scripts/prepare_data.py
```

**Kaggle-Zugang:** Den Schlüssel bekommt man auf kaggle.com unter Settings, API, "Create New Token". Dann trägt man `KAGGLE_USERNAME` und `KAGGLE_KEY` in die Datei `.env` ein. Jeder benutzt seinen eigenen Schlüssel. Die Datei `.env` kommt nie auf GitHub.

**Ohne Kaggle-Zugang:** Man lädt das ZIP auf der Kaggle-Seite über "Download" herunter und legt es unverändert in den Ordner `data/raw/`. Danach führt man `python scripts/download_data.py` aus. Das Skript entpackt die Daten nach `data/raw/p_vivax/`. Das ZIP kann man danach löschen.

## Andere Kamera im Test

Die Testbilder kommen von einer anderen Kamera und aus anderen Ausstrichen:

| | Training und Validierung | Test |
|---|---|---|
| Hintergrund | fast weiss | grau-gelblich |
| Farbe der Zellen | kräftig blau-violett | blass, grau-rosa |
| Grösse eines roten Blutkörperchens | ca. 108 Pixel | ca. 136 Pixel |
| Dateiformat | PNG | JPG |

Damit das Modell trotzdem funktioniert, machen wir drei Dinge:
1. **Farben angleichen** ([src/stain.py](src/stain.py)): Alle Bilder bekommen einen weissen Hintergrund und ähnliche Zellfarben. Das passiert für Training, Test und neue Bilder gleich.
2. **Bilder beim Training verändern** ([src/augment.py](src/augment.py)): Wir ändern zufällig Farbe, Schärfe, Grösse und Bildqualität. So lernt das Modell, auf die Form der Parasiten zu achten und nicht auf die Farbe.
3. **Grösse angleichen:** Jede Zelle wird auf 96 x 96 Pixel gebracht. Ganze Bilder werden so skaliert, dass die Zellen überall etwa gleich gross sind.

Der Unterschied verschwindet dadurch nicht ganz: Die Testzellen bleiben auch nach dem Angleichen heller (Notebook, Abschnitt 1.4).

## Training und Auswertung

Ein Training startet man so:

```bash
python scripts/train.py --task stage --model simplecnn
```

Ohne weitere Angaben fragt das Skript zuerst, wie viele Daten es benutzen soll: Schnelltest (5 %), Klein (20 %), Mittel (50 %) oder Alles (100 %). Für schnelle Versuche reicht ein kleiner Teil. Die drei Hauptmodelle haben wir mit allen Daten trainiert, die Parameterstudie mit 20 %. Die Auswahl ist bei gleichem `--seed` immer dieselbe, so lassen sich Läufe vergleichen.

Weitere Beispiele:

```bash
python scripts/train.py --task stage --model simplecnn --fraction 0.05 --epochs 3   # Schnelltest ohne Nachfrage
python scripts/train.py --task binary --model resnet18 --pretrained
python scripts/train.py --task smear --model simplecnn-deep --batch-size 16

python scripts/evaluate.py runs/<name>/best.pt --split val    # Auswertung auf der Validierung
python scripts/evaluate.py runs/<name>/best.pt --split test   # erst ganz am Schluss

python scripts/evaluate_segmentation.py --split val --show 3  # Wie gut findet die Segmentierung die Zellen?
python scripts/predict.py <bild.png> runs/<name>/best.pt      # ganzes Programm auf einem neuen Bild
python scripts/analyze_dataset.py                             # Grafiken der Datensatzanalyse neu erstellen
```

Was die Optionen bedeuten:

| Option | Möglichkeiten |
|---|---|
| `--task` | `stage`: Stadium jeder Zelle (6 Klassen). `binary`: Zelle gesund oder infiziert. `smear`: Welche Stadien kommen im ganzen Bild vor? |
| `--model` | `simplecnn` (unser eigenes CNN), `simplecnn-deep` (grösser, für ganze Bilder), `resnet18`, `mobilenet_v3_small` |
| `--pretrained` | Modell startet mit vortrainierten Gewichten (ImageNet) |

Jeder Lauf wird im Ordner `runs/<datum>_<task>_<modell>/` gespeichert. Neue Läufe kommen nicht auf GitHub, nur die finalen Modelle und Auswertungen (siehe [runs/README.md](runs/README.md)).

**Welche Metrik?** Wir benutzen den **Macro-F1** und nicht die Accuracy. Ein Modell, das immer "gesund" sagt, hätte schon über 95 % Accuracy, würde aber keinen einzigen Parasiten finden. Im Test gibt es keine weissen Blutkörperchen. Dort benutzen wir deshalb `macro_f1_present`, also den Durchschnitt nur über die Klassen, die vorkommen.

## Vergleich: Segmentierung und YOLO

Hier testen wir, ob YOLO die Zellen besser findet als Otsu + Watershed. YOLO braucht eigene Pakete: `pip install -r requirements-yolo.txt`. Die Ergebnisse stehen in [docs/yolo_val_results.md](docs/yolo_val_results.md), die Erklärung des Vergleichs in [docs/yolo_vergleich.md](docs/yolo_vergleich.md).

```bash
python scripts/prepare_yolo.py --mode cell      # Daten für YOLO vorbereiten (nur Zellen finden)
python scripts/prepare_yolo.py --mode stage     # Daten für YOLO mit allen 6 Klassen
python scripts/train_yolo.py --mode cell        # oder --scratch (ohne Vortraining) oder --mode stage
python scripts/compare_detection.py --split val \
    --yolo runs/yolo/<cell-run>/weights/best.pt --yolo runs/yolo/<stage-run>/weights/best.pt \
    --cell-model runs/<stage-run>/best.pt --show 3
python scripts/compare_detection.py --split test ...   # erst ganz am Schluss
```

## Daten in eigenen Notebooks benutzen

Alle benutzen dieselbe Aufteilung aus [src/data.py](src/data.py): Test sind die 120 offiziellen Testbilder, Validierung sind 15 % der Trainingsbilder (Seed 42). Zellen aus demselben Bild sind immer im gleichen Teil.

```python
import sys; sys.path.append("..")     # damit das Notebook den Ordner src findet
from torch.utils.data import DataLoader
from src.data import load_cells, CellDataset, cell_transform, balanced_sampler

train_ds = CellDataset(load_cells("train"), task="stage", transform=cell_transform(train=True))
val_ds = CellDataset(load_cells("val"), task="stage")
train_loader = DataLoader(train_ds, batch_size=128, sampler=balanced_sampler(train_ds.labels))
```

`load_cells()` und `load_smears()` geben Tabellen (pandas) zurück, `load_annotations()` die ursprünglichen Boxen.

## Ordner

| Ordner oder Datei | Inhalt |
|---|---|
| `data/raw/p_vivax/` | Originaldaten von Kaggle (nur lokal) |
| `data/processed/` | ausgeschnittene Zellen und verkleinerte Bilder |
| `data/yolo/` | Daten für YOLO (nur für den Vergleich) |
| `src/data.py` | Daten laden und aufteilen |
| `src/stain.py` | Farben angleichen |
| `src/augment.py` | Bilder beim Training zufällig verändern |
| `src/models.py` | unser eigenes CNN und die Vergleichsmodelle |
| `src/engine.py` | Training und Metriken |
| `src/segmentation.py` | Zellen finden mit Otsu + Watershed |
| `src/yolo.py` | YOLO vorbereiten und benutzen |
| `src/detection_eval.py` | Auswertung für das Finden der Zellen |
| `scripts/` | Programme für Download, Vorbereitung, Training und Auswertung. `report.py`, `compare_runs.py` und `export_model.py` gehören zur ersten Auswertung |
| `notebooks/` | Dokumentation und Training in Google Colab |
| `tests/` | Tests für die Auswertung und die gespeicherten Ergebnisse (`python -m pytest tests`) |
| `docs/` | Ergebnisse aller Läufe (`docs/ergebnisse/`, `docs/architekturstudie/`), [erste Auswertung](docs/erste_auswertung/README.md) mit kurzem Training, Datenanalyse (`docs/datenanalyse/`) und YOLO-Vergleich |
| `runs/` | finale Modelle und Auswertungen, eigene Läufe nur lokal ([Übersicht](runs/README.md)) |

## Zusammenarbeit

Die Regeln stehen in [CONTRIBUTING.md](CONTRIBUTING.md). Kurz gesagt: nie direkt auf `main` hochladen, für jede Aufgabe einen eigenen Branch erstellen und Änderungen über einen Pull Request mit Review einbringen.

## KI-Nutzung

Wir haben Claude (Anthropic) als KI-Werkzeug benutzt: beim Programmieren, bei der Auswertung und beim Formulieren der Texte. Alle Ergebnisse haben wir geprüft, und wir können den Code und die Texte selbst erklären.
