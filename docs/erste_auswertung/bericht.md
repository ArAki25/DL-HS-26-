# Erste Auswertung: Wie gut funktioniert das Deep Learning?

> **Stand 19. Dezember 2026.** Das ist unsere erste Einordnung, mit kurzem Training auf der CPU. Danach haben wir die Hauptmodelle auf der GPU viel länger trainiert und einen Fehler in der YOLO-Auswertung korrigiert (nicht annotierte Zellen am Bildrand zählten als Fehler). **Die Endergebnisse stehen im [Notebook](../../notebooks/DL_HS26_Malaria_Dokumentation.ipynb).** Was sich geändert hat und was gleich geblieben ist, steht in der [Einordnung](README.md).

Malaria-Diagnostik auf Blutausstrichen (BBBC041, *P. vivax*): Zellen lokalisieren, als gesund/infiziert klassifizieren und das Parasitenstadium bestimmen.

Diese Analyse fasst alle Experimente zusammen. Rohzahlen, Konfidenzintervalle und Abbildungen liegen in diesem Ordner:

| Datei | Inhalt |
|---|---|
| `results.md` / `results.json` | Zell-Klassifikation val und test, Ausstrich-Ebene |
| `run_comparisons.md` | gepaarte Modellvergleiche, Label-Shift-Analyse |
| `detection/summary_*.md` | Segmentierung vs. YOLO, ganze Pipeline |
| `export_*.json` | Grösse, MACs, CPU-Latenz, ONNX |

Die Befehle stehen am Ende des Dokuments.

---

## 1. Kurzfassung

1. **Infiziert vs. gesund funktioniert sehr gut, auch unter Domain Shift.**
   - Bestes Modell auf val: ResNet18, vortrainiert. PR-AUC 98.5 %, ROC-AUC 99.9 %, Sensitivität 98.4 % bei 99 % Spezifität.
   - Auf dem Testset (andere Kamera) fällt die PR-AUC nur auf 94–96 %. Das schwellenfreie Ranking der Zellen bleibt robust.
2. **Die Stadien-Klassifikation generalisiert nicht über die Kamera hinweg.**
   - Macro-F1 (vorhandene Klassen) fällt bei allen Modellen von 76–83 % (val) auf 48–60 % (test).
   - Am stärksten betroffen sind die seltenen Stadien: Auf test gibt es 11 Schizonten und 12 Gametozyten.
   - Ursache ist überwiegend **Covariate Shift** und nicht Label Shift. Eine EM-Prior-Korrektur nach Saerens et al. verschlechtert das Ergebnis deutlich (Abschnitt 6.3).
3. **Domain-Augmentation ist die wirksamste Massnahme gegen den Shift.**
   - Ohne Augmentation fällt der Recall infizierter Zellen auf test auf 70.3 %, mit Domain-Augmentation liegt er bei 87.1 %.
   - Differenz +16.8 pp, 95 %-CI [+11.1, +22.9].
4. **Knowledge Distillation** verbessert den MobileNetV3-Student messbar im Ranking.
   - PR-AUC infiziert: val +0.4 pp [+0.0, +0.9], test +1.1 pp [+0.3, +1.9].
   - Beim Macro-F1 ist der Effekt nicht belegt: val +2.1 pp, CI schliesst 0 ein.
   - Der Student hat 7.3× weniger Parameter und 30× weniger MACs. Mit ONNX ist er auf einem CPU-Kern ~3.6× schneller (0.72 vs. 2.59 ms pro Zelle).
5. **Lokalisierung: YOLO schlägt Otsu + Watershed deutlich.**
   - F1 +11.8 pp auf val und +15.5 pp auf test, beide CIs schliessen 0 aus.
   - Der Recall infizierter Zellen steigt von 72.8 % auf 93.8 % (val).
   - Die beste ganze Pipeline auf test ist **YOLO `cell` (vortrainiert) + ResNet18-Zell-CNN**: 78.9 % Recall infiziert gegenüber 65.7 % bei Segmentierung + CNN.
6. **End-to-End-YOLO (`stage`) bricht auf test ein.**
   - Der Recall infiziert fällt auf 15.2 %. Mit Schwellen pro Klasse liegt er bei 23.8 %.
   - Die auf val optimierten Schwellen übertragen sich nicht auf die neue Kamera.
   - Die zweistufige Architektur (Detektor + spezialisiertes Klassifikationsnetz) ist deutlich robuster: +55 pp Recall infiziert [+47.5, +62.3].

**Gesamturteil:** Als Screening-Werkzeug ("enthält der Ausstrich Parasiten, und wo?") ist das System brauchbar. Die Stadienbestimmung ist auf der Trainingskamera ordentlich (Macro-F1 83 %), auf einer neuen Kamera aber nicht zuverlässig. Für einen Einsatz auf fremden Geräten braucht es gelabelte Daten oder Domain Adaptation.

---

## 2. Daten und Versuchsaufbau

### 2.1 Datensatz und Splits

| | train | val | test |
|---|---|---|---|
| Bilder | 1026 | 182 | 120 |
| Zellen (ohne `difficult`) | 67 571 | 12 101 | 5 917 |
| rbc | 65 655 | 11 765 | 5 614 |
| leukocyte | 87 | 16 | **0** |
| ring | 299 | 54 | 169 |
| trophozoite | 1 258 | 215 | 111 |
| schizont | 150 | 29 | 11 |
| gametocyte | 122 | 22 | 12 |
| Anteil infizierter Zellen | 2.7 % | 2.6 % | **5.1 %** |
| Ringe unter den infizierten | 16 % | 17 % | **56 %** |
| infizierte Ausstriche | 74 % | 72 % | **96 % (115/120)** |
| Median Zelldurchmesser | 109 px | 109 px | **130 px** |

**Split-Regeln:**
- test ist der offizielle Test-Split des Datensatzes (andere Aufnahme-Kamera).
- val sind 15 % der Trainingsbilder, gruppiert nach Bild (Seed 42). Zellen desselben Bildes liegen also nie in train und val zugleich.
- Alle Entscheidungen fallen ausschliesslich auf val: Checkpoint-Auswahl, Schwellen, YOLO-Konfidenz, Modellwahl.
- test wurde erst am Schluss einmal ausgewertet. Danach wurde nichts mehr angepasst.

**Drei Verschiebungen zwischen train/val und test:**

| Art | Merkmale |
|---|---|
| Covariate Shift | Hintergrundhelligkeit ~237 vs. ~153, Zellen ~20 % grösser, andere Optik und Färbung |
| Label Shift | 3.5× mehr Ringe unter den Infizierten, doppelte Parasitämie, keine Leukozyten |
| Evaluationsrisiko | Nur 5 nicht infizierte Ausstriche, 11 Schizonten, 12 Gametozyten. Per-Class-F1 der seltenen Stadien auf test hat deshalb enorme Varianz. |

### 2.2 Pipeline

```
Ausstrich ──▶ Stain-Normalisierung (Weissabgleich + Reinhard in LAB, nur Vordergrund)
          ──▶ Lokalisierung: Otsu + Watershed (Hauptpipeline)  |  YOLO26n (Vergleich)
          ──▶ Zell-Crops 96×96 ──▶ CNN: 6 Klassen (rbc, leukocyte, ring, trophozoite, schizont, gametocyte)
          ──▶ P(infiziert) = Σ P(Stadium)  ──▶  Ausstrich-Ebene per Max-Aggregation (MIL)
```

### 2.3 Training (alle Zell-Modelle)

- **Klassen-Ungleichgewicht** (rbc 97 %): Balanced Sampler mit Gewicht ∝ n_c^(−0.5). Seltene Klassen werden so überrepräsentiert, ohne die Verteilung komplett zu glätten. 16 384 Samples pro Epoche, val immer vollständig in Originalverteilung.
- **Optimierung:** AdamW mit linearem Warmup (1 Epoche) und Cosine-Decay pro Batch. Bei vortrainierten Netzen hat der Backbone die Lernrate lr/10, der Kopf lr. Damit werden die ImageNet-Features nicht im ersten Schritt zerstört.
- **Modellauswahl:** Checkpoint mit maximalem Macro-F1 über die in val vorhandenen Klassen. Accuracy wäre wegen 97 % rbc wertlos.
- **Augmentation:**

  | Stufe | Inhalt |
  |---|---|
  | `domain` (Default) | Geometrie (RandomResizedCrop 0.7–1.0, Flips, Rotation ±15°) plus Domain-Augmentationen: LAB-Stain-Jitter, JPEG-Artefakte, Downscaling (andere Optik), Gaussian Blur (Fokus) |
  | `basic` | dieselbe Geometrie plus leichter ColorJitter |
  | `none` | keine Augmentation |

- **Knowledge Distillation:**
  - Loss: L = α·T²·KL(σ(z_t/T) ‖ σ(z_s/T)) + (1−α)·CE, mit α = 0.5 und T = 4.
  - Teacher ist der eingefrorene ResNet18 (`resnet18_pre`).
  - Der Faktor T² hält die Gradientenskala des Soft-Terms unabhängig von T (Hinton et al. 2015).
- **Hardware:** 4 CPU-Kerne, keine GPU. Daraus folgt das Budget von 12 Epochen à 16 384 Samples (≈ 2.9 Durchläufe über train). Siehe Limitationen.

### 2.4 Metriken und Statistik

- **Macro-F1 (vorh.):** ungewichteter Mittelwert der F1 über die im Split vorhandenen Klassen. Auf test entfällt leukocyte.
- **Infiziert-Metriken:**
  - P(infiziert) ist die Summe der vier Stadienwahrscheinlichkeiten.
  - PR-AUC ist bei 2.7 % Prävalenz aussagekräftiger als ROC-AUC.
  - Sensitivität bei 95/99 % Spezifität ist der klinisch relevante Arbeitspunkt.
- **Kalibrierung:** Expected Calibration Error (15 Bins, Top-1).
- **Unsicherheit:**
  - 95 %-Konfidenzintervalle aus Bootstrap über **Bilder** (1000–2000 Ziehungen). Zellen desselben Ausstrichs sind korreliert, ein Bootstrap über Zellen wäre zu optimistisch.
  - Modellvergleiche sind **gepaart**: In jeder Ziehung werden dieselben Bilder für beide Modelle verwendet.
  - Ein Unterschied gilt als *belegt*, wenn das CI der Differenz 0 ausschliesst.

---

## 3. Zell-Klassifikation (annotierte Boxen)

Diese Auswertung isoliert die Klassifikation: Die Crops kommen aus den Ground-Truth-Boxen, Lokalisierungsfehler spielen keine Rolle.

### 3.1 Validierung (gleiche Kamera)

| Modell | Param. | Macro-F1 [95 %-CI] | Bal. Acc. | F1 ring | F1 tropho. | F1 schizont | F1 gameto. | Recall inf. [CI] | Prec. inf. | PR-AUC inf. | Sens@99 %Spez | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **ResNet18 (vortr.)** | 11.2 M | **83.2** [78.6, 87.1] | 81.5 | **70.9** | **89.7** | 64.0 | 75.0 | 95.3 [92.8, 97.5] | **93.0** | 98.5 | 98.4 | 0.2 |
| MobileNetV3-S (vortr.) | 1.5 M | 75.6 [69.5, 80.7] | 78.6 | 61.2 | 86.1 | 58.6 | 57.1 | 95.9 [93.1, 98.1] | 85.3 | 97.5 | 97.8 | 0.3 |
| MobileNetV3-S + KD | 1.5 M | 77.7 [71.9, 82.5] | 78.6 | 62.3 | 86.1 | 57.1 | 70.0 | 95.3 [92.5, 97.6] | 88.7 | 98.0 | 98.4 | 0.3 |
| SimpleCNN (scratch) | 1.2 M | 81.1 [76.0, 85.0] | **86.2** | 56.6 | **89.7** | **66.7** | **80.0** | **97.5** [95.8, 99.1] | 85.2 | 97.4 | 98.4 | 0.4 |
| ResNet18, Aug. `basic` | 11.2 M | 80.9 [76.6, 84.6] | 82.1 | 66.7 | 87.0 | 65.5 | 66.7 | 96.6 [94.2, 98.4] | 90.1 | **98.8** | **98.8** | 0.2 |
| ResNet18, Aug. `none` | 11.2 M | 78.0 [72.5, 82.7] | 74.2 | 65.9 | 85.6 | 58.2 | 64.9 | 95.9 [93.7, 97.9] | **93.6** | 97.8 | **98.8** | 0.4 |

rbc erreicht bei allen Modellen F1 ≥ 99.7 %, leukocyte 91–100 %.

**Beobachtungen:**
- **Infiziert/gesund ist praktisch gelöst** (PR-AUC 97.4–98.8 %). Die Unterschiede zwischen den Modellen liegen beim Stadium.
- **Fehlerstruktur (ResNet18, val):**
  - Ringe werden mit rbc verwechselt: 11 von 54 als rbc, 14 rbc als Ring. Frühe Ringe sind kleine, schwach gefärbte Chromatinpunkte und morphologisch der schwierigste Fall.
  - Schizonten werden zu Trophozoiten (12 von 29). Das ist biologisch plausibel: Späte Trophozoiten und frühe Schizonten sind ein Kontinuum.
  - Siehe `confusion_resnet18_pre.png`.
- **Kalibrierung:** ECE ≤ 0.4 % bei allen Modellen. Die Top-1-Konfidenz ist auf val gut kalibriert, getrieben von den sehr sicheren rbc-Vorhersagen. Das Reliability-Diagramm (`pr_calibration.png`) zeigt für Konfidenzen zwischen 0.5 und 0.9 Abweichungen von bis zu ~15 pp. Dort liegen fast nur Parasiten.
- **Lernkurven** (`learning_curves.png`):
  - Ohne Augmentation geht der Train-Loss gegen 0, der Val-Loss steigt nach Epoche 6 leicht. Der beste Checkpoint liegt bei Epoche 6, ein klares Overfitting-Muster.
  - Bei Domain-Augmentation ist der beste Checkpoint in Epoche 9.
  - Die Val-Macro-F1 schwankt zwischen Epochen um ±3 pp. Das ist dieselbe Grössenordnung wie die Modellunterschiede, ein Hinweis auf die kleine Zahl seltener Zellen in val (16–54 pro Klasse).

### 3.2 Test (andere Kamera)

| Modell | Macro-F1 [95 %-CI] | Bal. Acc. | F1 ring | F1 tropho. | F1 schizont | F1 gameto. | Recall inf. [CI] | Prec. inf. | PR-AUC inf. | Sens@99 %Spez | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet18 (vortr.) | 55.2 [47.1, 64.3] | 53.1 | **71.8** | 64.8 | 25.0 | 15.4 | 87.1 [82.6, 91.2] | **86.8** | 94.1 | 90.8 | 0.5 |
| MobileNetV3-S (vortr.) | **60.2** [51.3, 67.6] | **65.1** | 60.8 | 60.6 | **54.5** | 26.7 | 96.7 [94.4, 98.7] | 65.3 | 94.4 | 90.4 | 2.2 |
| MobileNetV3-S + KD | 54.0 [45.0, 62.9] | 56.2 | 66.3 | 60.7 | 28.6 | 15.4 | 96.0 [93.4, 98.3] | 72.6 | 95.5 | 92.7 | 0.5 |
| SimpleCNN (scratch) | 48.8 [43.9, 53.7] | 51.1 | 71.1 | 58.0 | 15.4 | 0.0 | 97.4 [95.3, 99.3] | 83.3 | **96.4** | **97.0** | 1.5 |
| ResNet18, Aug. `basic` | 55.7 [46.6, 64.7] | 58.4 | 57.7 | **65.5** | 28.6 | **28.6** | **98.0** [96.4, 99.4] | 60.1 | 95.4 | 92.4 | 0.7 |
| ResNet18, Aug. `none` | 47.6 [40.5, 54.6] | 48.0 | 46.7 | 52.0 | 27.0 | 13.3 | 70.3 [65.1, 75.6] | **98.6** | 94.4 | 91.4 | 1.8 |

**Domain-Shift-Lücke val → test:**

| Modell | Δ Macro-F1 | Δ PR-AUC inf. |
|---|---|---|
| ResNet18 (domain) | −28.0 | −4.4 |
| MobileNetV3-S | −15.4 | −3.2 |
| MobileNetV3-S + KD | −23.7 | −2.5 |
| SimpleCNN | −32.4 | **−1.0** |
| ResNet18 (basic) | −25.2 | −3.4 |
| ResNet18 (none) | −30.3 | −3.4 |

**Interpretation:**
- **Ranking vs. Arbeitspunkt.** Die PR-AUC bleibt auf test bei 94–96 %. Die Modelle sortieren infizierte Zellen also weiterhin fast korrekt nach oben. Was kollabiert, ist der **Arbeitspunkt**: Recall und Precision des Argmax ändern sich gegenläufig und je Modell sehr unterschiedlich.
  - Ohne Augmentation: Recall 70 %, Precision 99 %. Das Modell wird auf der neuen Kamera konservativ.
  - Mit Aug. `basic`: Recall 98 %, Precision 60 %.
  - Für den Einsatz heisst das: Die Entscheidungsschwelle muss pro Gerät mit wenigen gelabelten Ausstrichen nachkalibriert werden. Das Netz selbst muss dafür nicht neu trainiert werden.
- **Typische Fehler auf test (ResNet18):**
  - 9 von 12 Gametozyten werden als Trophozoit klassifiziert, 29 von 111 Trophozoiten als Ring.
  - 36 rbc werden zu Ringen. Auf der dunkleren Kamera ähneln Färbeartefakte und Thrombozyten auf Erythrozyten dem Ring-Chromatin.
  - Dass Gametozyten zu Trophozoiten werden, ist bei *P. vivax* morphologisch naheliegend: Beide sind gross, einkernig und füllen die Zelle.
- **Seltene Stadien sind statistisch kaum belastbar.** Bei 11 Schizonten ändert eine einzige korrekt erkannte Zelle den F1 um ~10 pp. Die CIs des Macro-F1 sind auf test ±8 pp breit. Rangfolgen zwischen Modellen beim Macro-F1 auf test sind deshalb fast nie belegt (Abschnitt 4).
- **Kleine Modelle verlieren weniger.**
  - SimpleCNN und MobileNet verlieren bei der PR-AUC am wenigsten.
  - SimpleCNN hat auf test sogar die beste Sens@99 %Spez (97.0 % vs. 90.8 % für ResNet18).
  - Eine plausible Erklärung: ImageNet-Features mit hoher Kapazität passen sich stärker an kamera-spezifische Texturen an. Mit einem Seed ist das eine Hypothese, kein Befund.

---

## 4. Gepaarte Modellvergleiche

Differenz A − B in pp, 95 %-CI aus gepaartem Bootstrap über Bilder. ✓ = belegt (CI schliesst 0 aus). Vollständig in `run_comparisons.md`.

| Frage | A vs. B | Δ Macro-F1 val | Δ PR-AUC val | Δ Macro-F1 test | Δ PR-AUC test | Δ Recall inf. test |
|---|---|---|---|---|---|---|
| Bringt KD etwas? | MNv3+KD vs. MNv3 | +2.1 [−1.0, +5.6] | +0.4 [+0.0, +0.9] ✓ | −6.2 [−14.0, +2.3] | **+1.1 [+0.3, +1.9] ✓** | −0.7 [−3.1, +1.7] |
| Kostet Kompression etwas? | ResNet18 vs. MNv3+KD | **+5.5 [+0.9, +10.5] ✓** | +0.6 [−0.1, +1.6] | +1.3 [−1.1, +3.4] | −1.3 [−3.2, +0.4] | −8.9 [−13.0, −4.7] ✓ |
| Transfer vs. scratch | ResNet18 vs. SimpleCNN | +2.1 [−2.7, +7.2] | +1.1 [+0.2, +2.3] ✓ | +6.5 [−3.7, +17.0] | −2.2 [−4.6, +0.0] | −10.2 [−14.5, −6.2] ✓ |
| Aug. domain vs. basic | ResNet18 | +2.3 [−0.7, +5.5] | −0.2 [−0.7, +0.3] | −0.5 [−5.4, +3.9] | −1.2 [−2.7, +0.4] | −10.9 [−15.0, −7.0] ✓ |
| Aug. domain vs. keine | ResNet18 | +5.3 [−0.1, +11.0] | +0.7 [−0.1, +1.8] | **+7.6 [+0.5, +16.0] ✓** | −0.3 [−2.7, +2.1] | **+16.8 [+11.1, +22.9] ✓** |
| Aug. basic vs. keine | ResNet18 | +3.0 [−2.3, +8.3] | +0.9 [+0.2, +1.9] ✓ | +8.1 [−1.4, +17.8] | +0.9 [−1.1, +3.1] | **+27.7 [+21.8, +33.4] ✓** |

**Was belegt ist und was nicht:**

- **Augmentation ist der wichtigste Hebel gegen den Domain Shift.**
  - Ohne Augmentation verliert ResNet18 auf test 17–28 pp Recall infiziert. Das ist der grösste und eindeutigste Effekt der ganzen Studie.
  - Domain-Aug. verbessert zusätzlich den Macro-F1 auf test (+7.6 pp, belegt).
  - Ob die Domain-Augmentationen (Stain-Jitter, JPEG, Downscaling, Blur) besser sind als Geometrie mit leichtem ColorJitter (basic), ist **nicht** entschieden. Beim Macro-F1 ist keine Differenz belegt. Basic hat auf test den höheren Recall, aber 27 pp weniger Precision, also nur einen anderen Arbeitspunkt bei gleicher PR-AUC.
- **Knowledge Distillation:**
  - Belegt ist die konsistente Verbesserung der PR-AUC auf val und test. Die Soft-Targets des Teachers verbessern das Ranking, insbesondere die Trennung infiziert/gesund.
  - Beim Macro-F1 ist der Effekt auf val positiv, aber nicht signifikant, auf test sogar negativ (n. s.).
  - Ehrliche Lesart: KD macht den Student zu einem besseren Ranker, der Argmax-Arbeitspunkt bleibt aber instabil.
- **Kapazität:**
  - Auf val ist ResNet18 dem destillierten Student beim Macro-F1 klar überlegen (+5.5 pp, belegt).
  - Auf test ist das nicht mehr belegt, und der Student hat dort sogar den höheren Recall. Die zusätzliche Kapazität hilft also in-distribution, nicht out-of-distribution.
- **Transfer Learning vs. scratch:**
  - Auf val ist nur die PR-AUC belegt besser (+1.1 pp).
  - Auf test hat SimpleCNN 10 pp mehr Recall infiziert (belegt) bei einer tendenziell besseren PR-AUC.
  - Vortraining ist hier also **kein** klarer Vorteil. Das widerspricht der gängigen Intuition und passt zur Beobachtung aus 3.2.

---

## 5. Ausstrich-Ebene (Multiple Instance Learning)

Der Ausstrich gilt als positiv, wenn max_i P(infiziert | Zelle i) ≥ t. Die Schwelle t wird auf val per Youden-Index gewählt. Die Parasitämie ist der Anteil der als infiziert klassifizierten Zellen. Ein eigenes Netz wird nicht trainiert.

| Modell | val: AUC | val: Sens. | val: Spez. | val: Parasitämie-MAE | test: Sens. | test: Parasitämie-MAE | test: Bias |
|---|---|---|---|---|---|---|---|
| ResNet18 | 97.5 | 90.1 | 96.1 | 0.40 pp | 70.4 | 1.04 pp | −0.18 pp |
| MNv3 | 96.5 | 90.1 | 98.0 | 0.61 pp | 89.6 | 2.62 pp | +2.25 pp |
| MNv3 + KD | 96.8 | 90.1 | 98.0 | 0.55 pp | 90.4 | 1.86 pp | +1.42 pp |
| SimpleCNN | 96.2 | **92.4** | 96.1 | 0.59 pp | 67.8 | 1.02 pp | +0.90 pp |
| ResNet18 basic | **97.6** | 90.8 | 98.0 | 0.46 pp | **90.4** | 2.90 pp | +2.70 pp |
| ResNet18 none | 96.8 | **92.4** | 94.1 | **0.34 pp** | 75.7 | 1.64 pp | −1.59 pp |

- **val:**
  - Bei ~96–98 % Spezifität erkennen alle Modelle 90–92 % der infizierten Ausstriche.
  - Die Parasitämie wird mit 0.3–0.6 pp mittlerem absolutem Fehler geschätzt, bei einer mittleren Parasitämie von 2.8 %.
  - Der Bias ist bei ResNet18 praktisch null (+0.03 pp). Das ist für die klinische Verlaufskontrolle die relevante Grösse.
- **test:**
  - Die auf val gewählte Schwelle liegt bei 0.95–0.99. Auf der neuen Kamera ist sie zu streng: Die Sensitivität fällt bei ResNet18 auf 70 %.
  - Die AUC auf test (98–100 %) und die Spezifität (100 %) sind **nicht interpretierbar**. Es gibt nur 5 negative Ausstriche.
  - Klinisch heisst das: Bei einer neuen Kamera muss die Schwelle auf einem kleinen Kalibrierset neu gesetzt werden. Dass das Ranking intakt bleibt, zeigen die PR-AUC-Werte aus 3.2.

---

## 6. Ganze Pipeline: Segmentierung vs. YOLO

**Aufbau:**
- Gleiche Auswertung für alle Methoden: Greedy-Matching mit IoU ≥ 0.5, val-Schwellen auf test unverändert übernommen.
- Zell-CNN ist ResNet18 (`resnet18_pre`).
- YOLO-Gewichte vom Team: YOLO26n, imgsz 768, 100 Epochen.
- Die Metadaten (`yolo_meta.json`: Zellgrösse 48 px, Normalisierung) wurden aus den Trainingsargumenten der `best.pt` rekonstruiert. Die Plausibilität ist dadurch belegt, dass `seg` die Teamzahlen exakt reproduziert (F1 79.0, Recall infiziert 72.8 vs. 72.5).

### 6.1 Lokalisierung (klassenagnostisch)

| Pipeline | val: F1 [CI] | val: Recall inf. | test: F1 [CI] | test: Recall inf. | test: Zählfehler | test: AP50 | ms/Bild (CPU) |
|---|---|---|---|---|---|---|---|
| Otsu + Watershed | 79.0 [76.7, 81.2] | 72.8 | 73.5 [70.3, 76.5] | 73.3 | 28.1 % | – | 242–333 |
| YOLO `cell` vortr. | 90.8 [90.3, 91.4] | **93.8** | 89.0 [87.6, 90.3] | **88.4** | 10.1 % | 92.1 | 175–201 |
| YOLO `cell` scratch | **91.6** [91.2, 92.1] | 86.2 | 89.9 [88.4, 91.4] | 83.8 | 10.3 % | 93.2 | 169–194 |
| YOLO `stage` | 91.5 [91.0, 92.0] | 62.8 | **91.5** [90.8, 92.3] | 54.8 | **7.7 %** | **94.2** | 164–195 |

- **Gegenüber Otsu + Watershed** liegen alle YOLO-Varianten auf val +11.8 bis +12.7 pp und auf test +15.5 bis +18.1 pp höher, alles belegt.
  - Die klassische Segmentierung leidet stärker unter dem Shift: −5.5 pp F1, Zählfehler 18 % → 28 %. Otsu-Schwelle und Watershed-Marker sind an Zellgrösse und Helligkeit gekoppelt.
- **Vortrainiert vs. scratch:**
  - Scratch hat den belegt höheren F1 (+0.8 pp val, +0.9 pp test).
  - Vortrainiert findet aber belegt mehr infizierte Zellen: +7.5 pp [+3.4, +11.6] auf val.
  - Für Malaria-Screening ist der Recall infizierter Zellen die relevante Metrik, nicht der F1 über 97 % rbc.
- **YOLO `stage`** hat den besten klassenagnostischen F1, verliert aber infizierte Zellen. Der Recall infiziert liegt mit 55–63 % noch unter der Segmentierung. Die Konfidenz für Parasiten-Boxen ist niedriger als für rbc, und die globale Schwelle 0.65 (auf den rbc-dominierten F1 optimiert) schneidet sie ab.

**IoU-Sensitivität** (val; Schwellen jeweils neu auf val gewählt, `detection/summary_val_iou*.md`):

| Pipeline | F1 @ IoU 0.3 | F1 @ 0.5 | F1 @ 0.75 |
|---|---|---|---|
| Otsu + Watershed | 81.9 | 79.0 | **56.6** |
| YOLO `cell` vortr. | 90.9 | 90.8 | **89.1** |
| YOLO `cell` scratch | 91.7 | 91.6 | **69.0** |
| YOLO `stage` | 91.5 | 91.5 | 88.2 |

Bei strenger Überlappung (IoU 0.75) zeigt sich ein deutlicher Unterschied, den IoU 0.5 verdeckt:
- Das **scratch-Modell liefert deutlich ungenauere Boxen** (−22 pp), das vortrainierte bleibt fast stabil.
- Der Vorsprung von scratch bei IoU 0.5 (+0.8 pp) ist damit ein Artefakt der lockeren Matching-Schwelle.
- Vortraining verbessert also die Boxqualität und den Recall infizierter Zellen. Für die nachgelagerte Klassifikation zählen beide, weil der Crop die ganze Zelle enthalten muss.
- Auch die Segmentierung fällt bei IoU 0.75 stark ab (−22 pp). Watershed schneidet überlappende Zellen ungenau.

### 6.2 Ganze Pipeline: Box gefunden und Klasse richtig

| Pipeline | val: Macro-F1 [CI] | val: Recall inf. [CI] | test: Macro-F1 [CI] | test: Recall inf. [CI] | test: F1 inf. | test: Parasitämie-MAE |
|---|---|---|---|---|---|---|
| Seg + CNN (Hauptpipeline) | 64.8 [58.7, 70.6] | 67.8 [60.5, 75.1] | 40.5 [34.4, 47.1] | 65.7 [58.1, 72.9] | 65.2 | 2.13 pp |
| **YOLO `cell` vortr. + CNN** | 75.3 [69.8, 79.9] | **90.0** [85.8, 93.7] | **42.6** [40.0, 45.2] | **78.9** [73.3, 84.5] | **76.0** | 2.15 pp |
| YOLO `cell` scratch + CNN | 75.1 [69.7, 79.3] | 80.9 [75.8, 85.9] | 42.1 [39.8, 44.3] | 73.3 [67.5, 79.1] | 72.2 | 2.33 pp |
| YOLO `stage` + CNN | 61.8 [55.5, 66.6] | 59.7 [51.9, 66.8] | 34.7 [32.0, 37.2] | 45.2 [38.2, 51.8] | 52.3 | 2.92 pp |
| YOLO `stage` End-to-End | 64.8 [58.1, 69.7] | 61.3 [53.8, 68.1] | 25.9 [23.6, 28.2] | 15.2 [11.1, 19.6] | 26.0 | 4.82 pp |
| YOLO `stage` E2E, Schwelle/Klasse | **77.0** [71.0, 81.5] | **90.0** [86.5, 93.3] | 28.9 [26.7, 31.0] | 23.8 [18.8, 29.5] | 37.7 | 4.35 pp |

**Zentrale Befunde:**

1. **Der Detektor ist der Flaschenhals der Hauptpipeline.**
   - Mit demselben Zell-CNN steigt der Recall infiziert durch YOLO statt Watershed um 22 pp auf val und 13 pp auf test (beide belegt).
   - Der Vergleich gegen 3.1 zeigt den Verlust durch die Lokalisierung. Auf annotierten Boxen erreicht das CNN 95 % Recall infiziert, mit Watershed-Boxen 68 %.
2. **E2E mit Schwelle pro Klasse ist auf val gleichauf mit YOLO + CNN.** Macro-F1 +1.6 pp für E2E-pc, Recall infiziert ±0.0, beides n. s.
   - Die Schwellen pro Klasse (auf val per Koordinatenabstieg gewählt) beheben das Konfidenzproblem aus 6.1 vollständig: Recall infiziert 61 % → 90 %.
3. **Auf test kehrt sich das um.**
   - E2E bricht auf 15 % Recall infiziert ein, E2E-pc auf 24 %.
   - YOLO `cell` + CNN hält 79 % (+55 pp gegenüber E2E-pc, belegt).
   - Die Klassenschwellen sind auf die Konfidenzverteilung der Trainingskamera überangepasst. Die Ring-Schwelle 0.75 lässt auf test fast keine Ringe mehr durch: F1 ring 5.6 %.
   - Die zweistufige Architektur ist robuster. Der Detektor muss nur "Zelle ja/nein" lernen, eine Aufgabe mit 86 000 Beispielen. Die Stadienentscheidung trifft ein Netz mit Domain-Augmentation und balanciertem Sampling auf 96-px-Crops. E2E-YOLO sieht Parasiten nur bei 48 px Zellgrösse und ohne Rebalancing.
4. **Macro-F1 auf test ist für alle Pipelines niedrig (26–43 %).** Schizont und Gametozyt werden mit YOLO-Boxen auf test **nie** korrekt erkannt (F1 0). Bei 11 bzw. 12 Zellen ist das zwar statistisch dünn, aber konsistent über alle YOLO-Varianten.

Beispielbilder: `detection/example_val.png`, `detection/example_test.png` (grün = Annotation, rot = Vorhersage). Das Testbild zeigt typische Fehler:
- YOLO `stage` übersieht infizierte Zellen.
- Watershed fasst überlappende Zellen zusammen.
- Am Bildrand liefern alle Methoden Boxen für angeschnittene Zellen, die nicht annotiert sind. Das senkt die Precision aller Methoden gleichermassen.

### 6.3 Ist die Test-Lücke Label Shift oder Covariate Shift?

Der Test-Split hat 3.5× mehr Ringe unter den Infizierten. Wäre die Lücke reiner **Prior Shift** (p(x|y) gleich, nur p(y) anders), liesse sie sich ohne Test-Labels korrigieren. Dazu schätzt man π_test per EM aus den unbeschrifteten Posteriors und gewichtet um: p_t(y|x) ∝ p_s(y|x)·π_t(y)/π_s(y) (Saerens, Latinne & Decaestecker 2002). Quellprior ist die val-Verteilung, auf der die Posteriors kalibriert sind.

| Modell | Anteil infiziert: geschätzt / wahr | Macro-F1 vorher → nachher | Δ [95 %-CI] |
|---|---|---|---|
| ResNet18 | 16.5 % / 5.1 % | 55.2 → 42.7 | −12.5 [−19.0, −7.3] ✓ |
| MNv3 + KD | 22.4 % / 5.1 % | 54.0 → 39.6 | −14.4 [−23.5, −7.1] ✓ |
| SimpleCNN | 52.2 % / 5.1 % | 48.8 → 20.7 | −28.0 [−32.4, −22.7] ✓ |
| ResNet18 Aug. `none` | **5.3 % / 5.1 %** | 47.6 → 47.9 | +0.3 [−5.6, +4.6] |

Die EM-Korrektur **schadet** belegt, ausser beim Modell ohne Augmentation, wo sie neutral ist:
- EM überschätzt den Infektionsanteil um das 3- bis 10-Fache. Auf der neuen Kamera erzeugt jedes Modell zusätzliche Ring-Posteriors auf gesunden Zellen, und die Prior-Iteration verstärkt diese positiv rückgekoppelt.
- Damit ist die Label-Shift-Annahme p(x|y) = konstant **widerlegt**. Die Lücke val → test ist primär **Covariate Shift** (Optik, Färbung, Zellgrösse).
- Prior-Korrekturen helfen hier nicht. Sinnvolle Gegenmittel sind solche, die p(x) angleichen: stärkere Farb- und Skalen-Augmentation, Stain-Normalisierung auf eine Referenz pro Gerät, Test-Time-Adaptation der BatchNorm-Statistiken oder wenige gelabelte Bilder der Zielkamera für Fine-Tuning und Schwellenkalibrierung.
- Am Modell ohne Augmentation schätzt EM den Prior fast exakt (5.3 vs. 5.1 %). Bei diesem Modell erzeugt der Shift weniger Falsch-Positive (Precision 98.6 %), es verliert stattdessen Recall.

---

## 7. Effizienz und Deployment

Gemessen auf einem CPU-Kern (Intel Xeon 2.1 GHz, 1 Thread), Eingabe 96×96, Median über 100 Läufe. PyTorch-Eager bei Batch 1 schwankt auf der geteilten VM stark (±2×). Massgeblich sind ONNX Runtime und Batch 64. Abweichung ONNX vs. PyTorch ≤ 8·10⁻⁶ (max. |Δlogit|).

| Modell | Parameter | Gewichte (FP32) | MACs/Zelle | ONNX ms/Zelle (bs 1) | PyTorch ms/Zelle (bs 64) | Macro-F1 val | PR-AUC inf. test |
|---|---|---|---|---|---|---|---|
| ResNet18 | 11.18 M | 42.7 MB | 333 M | 2.59 | 6.7–9.3 | 83.2 | 94.1 |
| MobileNetV3-S + KD | 1.52 M | 5.9 MB | **11 M** | **0.72** | **1.1** | 77.7 | **95.5** |
| MobileNetV3-S | 1.52 M | 5.9 MB | 11 M | 0.71 | 1.0–1.3 | 75.6 | 94.4 |
| SimpleCNN | 1.17 M | 4.5 MB | 475 M | 2.68 | 15–16 | 81.1 | 96.4 |

- Ein Ausstrich hat ~66 Zellen. Die Klassifikation kostet mit dem destillierten MobileNet ~50 ms pro Bild auf einem Kern, mit ResNet18 ~170 ms. Der YOLO-Detektor braucht zusätzlich ~170–200 ms pro Bild (4 Kerne).
- **Destillierter Student:**
  - 7.3× kleiner, 30× weniger MACs und ~3.6× schneller als der Teacher.
  - Auf val kostet das 5.5 pp Macro-F1 (belegt). Auf test ist die Differenz nicht belegt, und die PR-AUC ist sogar höher.
  - Für ein Smartphone- oder Edge-Szenario ist er die bessere Wahl.
- SimpleCNN hat trotz weniger Parameter die meisten MACs: keine frühe Downsampling-Stufe, volle Auflösung in den ersten Convs. Parameterzahl ist kein Mass für Inferenzkosten.

---

## 8. Limitationen

1. **Ein Seed pro Konfiguration.** Die Epochen-zu-Epochen-Schwankung der Val-Macro-F1 (±3 pp) liegt in der Grössenordnung vieler Modellunterschiede. Die Bootstrap-CIs erfassen nur die Stichprobenvarianz der Bilder, nicht die Trainingsvarianz (Initialisierung, Sampling). Belegte Unterschiede unter ~3 pp sind deshalb vorsichtig zu lesen. Mehrere Seeds waren mit dem CPU-Budget nicht machbar (≈ 30 min pro ResNet-Lauf).
2. **Begrenztes Trainingsbudget.** 12 Epochen à 16 384 Samples sind ≈ 2.9 Durchläufe über train. Die Val-Kurven sind zum Ende flach (`learning_curves.png`), die Modelle sind also nahe am Plateau. Auf einer GPU wären längeres Training und eine Hyperparametersuche (lr, KD-α/T, Sampler-Exponent) der nächste Schritt.
3. **Sehr kleine Fallzahlen seltener Klassen.**
   - val: 16 Leukozyten, 22 Gametozyten, 29 Schizonten.
   - test: 11 Schizonten, 12 Gametozyten, 5 negative Ausstriche.
   - Per-Class-F1 dieser Klassen und Ausstrich-Spezifität auf test haben Konfidenzintervalle von ±20–40 pp.
4. **Ein einziges Zielgerät.** Der Test-Split ist eine andere Kamera, aber nur eine. Aussagen zur Generalisierung auf beliebige Mikroskope sind damit nicht abgesichert.
5. **YOLO-Metadaten rekonstruiert.** Zellgrösse und Normalisierung der YOLO-Läufe wurden aus den Trainingsargumenten rekonstruiert. Die exakte Reproduktion der Segmentierungszahlen und die zu den Teamzahlen passenden YOLO-Werte (F1 90.8 vs. 90.9) sprechen für Korrektheit. Eine Bestätigung durch die Teammitglieder steht aus.
6. **Annotation.** Angeschnittene Zellen am Bildrand sind nur teilweise annotiert. Die Inter-Rater-Übereinstimmung bei Stadien ist in der Literatur nicht perfekt (Trophozoit/Schizont-Kontinuum). Ein Teil der "Fehler" bei seltenen Stadien ist vermutlich Label-Rauschen.
7. **Nicht durchgeführt:** Normalisierungs-Ablation (`--normalize none`), ein eigenes Ausstrich-Netz statt MIL-Aggregation und Test-Time-Adaptation.

---

## 9. Fazit und Empfehlungen

| Frage | Antwort |
|---|---|
| Erkennt das System infizierte Zellen? | **Ja.** PR-AUC 98.5 % (val) und 94–96 % (test). Mit kalibrierter Schwelle ≥ 98 % Sensitivität bei 99 % Spezifität auf der Trainingskamera. |
| Bestimmt es das Stadium zuverlässig? | Auf der Trainingskamera **ordentlich** (Macro-F1 83 %, Ringe 71 %, Trophozoiten 90 %). Auf neuer Kamera **nein** (Macro-F1 ≤ 60 %). |
| Welche Lokalisierung? | **YOLO `cell` vortrainiert.** Bester Recall infizierter Zellen, präziseste Boxen (IoU 0.75), robust auf test. |
| Welche Gesamtarchitektur? | **Zweistufig: YOLO `cell` + Zell-CNN.** E2E-YOLO ist nur auf val konkurrenzfähig und kollabiert unter Domain Shift. |
| Welches Zell-Modell? | Für maximale Qualität ResNet18 (vortrainiert, Domain-Aug.). Für Edge/Smartphone MobileNetV3-S mit KD: 7× kleiner, ~3.6× schneller, belegt besseres Ranking als ohne KD. |
| Was bringt am meisten? | **Domain-Augmentation** (+17 pp Recall infiziert auf test gegenüber ohne). Erst danach Architektur oder Distillation. |

**Empfehlungen für den Einsatz:**
1. Pro neuem Mikroskop wenige (≈ 10–20) gelabelte Ausstriche zur Schwellenkalibrierung erfassen. Das Ranking ist robust, der Arbeitspunkt nicht.
2. Covariate Shift gezielt angehen: Test-Time-BN-Adaptation, stärkere Farb- und vor allem Skalen-Augmentation (Zellen auf test ~20 % grösser, RandomResizedCrop deckt nur Verkleinerung ab), Stain-Normalisierung auf eine gerätespezifische Referenz.
3. Seltene Stadien gezielt nachannotieren. Bei 11–29 Beispielen ist keine belastbare Aussage über Schizonten und Gametozyten möglich.

---

## 10. Reproduktion

```bash
# Daten
python scripts/download_data.py && python scripts/prepare_data.py

# Zell-Modelle (CPU, je ~25–75 min)
T="python scripts/train.py --task stage --fraction 1 --samples-per-epoch 16384 --schedule batch --workers 3"
F="--pretrained --epochs 12 --backbone-lr 1e-4 --warmup-epochs 1"
$T --model resnet18 $F --name resnet18_pre
$T --model mobilenet_v3_small $F --name mobilenet_pre
$T --model mobilenet_v3_small $F --teacher runs/resnet18_pre/best.pt --name mobilenet_pre_kd
$T --model simplecnn --epochs 15 --name simplecnn_scratch
$T --model resnet18 $F --augment basic --name resnet18_pre_augbasic
$T --model resnet18 $F --augment none  --name resnet18_pre_augnone

# Auswertung
python scripts/report.py runs/resnet18_pre runs/mobilenet_pre runs/mobilenet_pre_kd runs/simplecnn_scratch \
    runs/resnet18_pre_augbasic runs/resnet18_pre_augnone --out docs/erste_auswertung --bootstrap 1000
python scripts/compare_runs.py --out docs/erste_auswertung --bootstrap 1000
python scripts/export_model.py runs/<run>/best.pt --threads 1 --runs 100

# Segmentierung vs. YOLO (zuerst val, Schwellen werden gespeichert; test genau einmal)
Y="--yolo runs/yolo/cell_pretrained_Model1/weights/best.pt --yolo runs/yolo/cell_scratch_Model2/weights/best.pt \
   --yolo runs/yolo/stage_e2e_Model3/weights/best.pt --cell-model runs/resnet18_pre/best.pt"
python scripts/compare_detection.py --split val  $Y --out runs/compare/val_full
python scripts/compare_detection.py --split val  $Y --iou 0.3  --out runs/compare/val_iou30
python scripts/compare_detection.py --split val  $Y --iou 0.75 --out runs/compare/val_iou75
python scripts/compare_detection.py --split test $Y --op-file runs/compare/val_full/operating_points.json --out runs/compare/test_full
```

**Literatur:**
- Hinton, Vinyals & Dean (2015): *Distilling the Knowledge in a Neural Network.*
- Saerens, Latinne & Decaestecker (2002): *Adjusting the Outputs of a Classifier to New a Priori Probabilities.* Neural Computation 14(1).
- Reinhard et al. (2001): *Color Transfer between Images.*
- Ljosa, Sokolnicki & Carpenter (2012): *Annotated high-throughput microscopy image sets for validation* (BBBC).
