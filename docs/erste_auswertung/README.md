# Erste Auswertung: unsere erste Einordnung

Bevor wir die Hauptmodelle lange auf der GPU trainiert haben, haben wir dieselben drei Netze kürzer auf der CPU trainiert und ausgewertet. Der ganze Bericht dazu ist [bericht.md](bericht.md) (19. Dezember 2026, Janarthanan Ragunathan).

**Als Endergebnis gelten die Zahlen im [Notebook](../../notebooks/DL_HS26_Malaria_Dokumentation.ipynb).** Diese Seite zeigt, was sich seither geändert hat und welche Aussagen in beiden Auswertungen gleich sind.

## Was anders war

| | Notebook (Hauptmodelle) | Erste Auswertung |
|---|---|---|
| Rechner | Google Colab, Tesla T4 | CPU mit 4 Kernen |
| Training | 20 Epochen mit je 67'571 Zellen, rund 1.35 Mio. gezogene Zellen | 12 Epochen (`SimpleCNN` 15) mit je 16'384 Zellen, rund 0.20 (0.25) Mio. gezogene Zellen |
| Lernrate der vortrainierten Netze | `1e-3` für alle Schichten | `1e-3` für den Kopf, `1e-4` für den Rest, 1 Epoche Warmup |
| Senken der Lernrate | nach jeder Epoche | nach jedem Batch |
| Zellen am Bildrand (nur beim Finden der Zellen) | nicht annotierte Randzellen werden ignoriert | zählen noch als Fehler, die Korrektur kam erst danach |
| YOLO-Schwelle, auf der Validierung gewählt | 0.40 | 0.65 bis 0.70, wegen der gezählten Randzellen |

Aufteilung der Bilder, Farbnormalisierung, Sampler und Augmentation waren gleich.

## Einordnen der Zellen: Welches Netz ist das beste?

Macro-F1 über die vorhandenen Klassen:

| Modell | Val, Notebook | Val, erste Auswertung | Test, Notebook | Test, erste Auswertung |
|---|:---:|:---:|:---:|:---:|
| `SimpleCNN` | **0.851** | 0.811 | **0.651** | 0.488 |
| `ResNet-18` | 0.810 | **0.832** | 0.569 | 0.552 |
| `MobileNetV3-Small` | 0.840 | 0.756 | 0.523 | **0.602** |

- **Die Reihenfolge ist nicht stabil.** Im Notebook liegt `SimpleCNN` auf der Validierung vorne, hier `ResNet-18`. Der Unterschied zwischen `ResNet-18` und `SimpleCNN` ist auch hier nicht gesichert: +2.1 Prozentpunkte, 95-%-Intervall [−2.7, +7.2].
- **Eine mögliche Erklärung:** Ein Netz ohne Vortraining braucht länger. `SimpleCNN` hat im Notebook rund 5.5-mal so viele Zellen gesehen wie hier. `ResNet-18` erreicht dagegen mit der kleineren Lernrate auch nach kurzem Training viel. Wir haben beides gleichzeitig geändert und können die Ursachen deshalb nicht trennen.
- **Was daraus folgt:** `SimpleCNN` hält mit den vortrainierten Netzen mit. Dass es das beste ist, können wir nicht belegen.

## Was beide Auswertungen gleich zeigen

- **YOLO findet die Zellen besser** als Otsu + Watershed, auf der Validierung und im Test.
- **YOLO allein (`stage`) versagt auf der neuen Kamera.** Es erkennt im Test nur 37.6 % der infizierten Zellen (Notebook) und 15.2 % (hier, mit höherer Schwelle).
- **Die Stadien klappen auf der neuen Kamera viel schlechter** als auf der Validierung, bei allen Netzen.
- **Augmentation hilft.** Im Notebook gilt das für `SimpleCNN` auf der Validierung (Abschnitt 9.1). Hier gilt es für `ResNet-18` auch im Test: 87.1 % statt 70.3 % erkannte infizierte Zellen, +16.8 Prozentpunkte [+11.1, +22.9].

## Was wir nur hier getestet haben

**Die ganze Kette mit `ResNet-18`.** Eine infizierte Zelle zählt hier als erkannt, wenn sie gefunden *und* als infiziert eingestuft wurde:

| Kette | Recall infiziert, Val | Recall infiziert, Test |
|---|:---:|:---:|
| Otsu + Watershed, dann `ResNet-18` | 67.8 % | 65.7 % |
| YOLO `cell`, dann `ResNet-18` | **90.0 %** | **78.9 %** |
| YOLO `stage` allein | 61.3 % | 15.2 % |

Mit der korrigierten Schwelle von 0.40 findet YOLO mehr Zellen, die Werte mit YOLO wären also vermutlich höher. Für `SimpleCNN` haben wir die Kette noch nicht gemessen.

**Knowledge Distillation:** `MobileNetV3-Small` lernt zusätzlich von `ResNet-18`. Beim Macro-F1 ist kein Vorteil gesichert (Validierung +2.1 [−1.0, +5.6], Test −6.2 [−14.0, +2.3]).

**Liegt der schwächere Test an der anderen Mischung der Stadien?** Eine Korrektur dafür (EM-Verfahren nach Saerens et al. 2002) verbessert kein Modell gesichert und verschlechtert fünf von sechs deutlich. Das spricht eher für die andere Kamera als Ursache.

## Dateien

| Datei | Inhalt | Skript |
|---|---|---|
| [bericht.md](bericht.md) | der ganze Bericht mit allen Befehlen | |
| [results.md](results.md), [results.json](results.json) | Einordnen der Zellen, Validierung und Test | `scripts/report.py` |
| [run_comparisons.md](run_comparisons.md) | Vergleiche zwischen je zwei Modellen mit Konfidenzintervall, Korrektur der Stadien-Mischung | `scripts/compare_runs.py` |
| [detection/](detection) | Finden der Zellen und ganze Kette, noch ohne die Korrektur der Randzellen | `scripts/compare_detection.py` |
| `export_*.json` | Grösse und Geschwindigkeit der Modelle auf der CPU | `scripts/export_model.py` (für ONNX zusätzlich `pip install onnx onnxscript onnxruntime`) |

Die Gewichte dieser Modelle liegen nicht im Repository.
