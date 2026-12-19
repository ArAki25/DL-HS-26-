# YOLO-Vergleich – Ergebnisse auf Split `val`

Auswertung auf 182 Validierungsbildern (12'101 Zellen), 95 %-CI aus paired Bootstrap über Bilder. Hardware: AMD Ryzen AI Max+ 395 (CPU).

## Lokalisierung (klassen-agnostisch)

| Pipeline | Precision | Recall | F1 [95 %-CI] | Δ F1 [95 %-CI] | Recall infiziert | Zählfehler | AP50 | ms/Bild |
|---|---|---|---|---|---|---|---|---|
| seg (Otsu + Watershed) | 77.4 | 80.6 | 79.0 [76.7, 81.2] | Baseline | 72.5 | 18.0 | – | ~320 |
| YOLO `cell` (vortrainiert, 100 Ep.) | 86.4 | 95.9 | 90.9 [90.4, 91.4] | +11.9 [+10.0, +13.9] | **93.8** | 13.0 | 92.5 | 221 |
| YOLO `cell --scratch` (100 Ep.) | **87.5** | 96.1 | **91.6** [91.2, 92.1] | +12.7 [+10.7, +14.6] | 86.9 | 12.5 | **95.1** | 220 |
| YOLO `stage` (End-to-End, 100 Ep.) | 87.3 | **96.2** | 91.5 [91.1, 92.0] | +12.6 [+10.5, +14.6] | 62.2 | **11.3** | 93.8 | **200** |

## End-to-End-Pipeline (`stage`, Box gefunden UND Klasse richtig)

| Pipeline | Macro-F1 | F1 infiziert | Recall infiziert | Parasitämie-MAE (pp) | Sens. Bild | F1 rbc | F1 leukocyte | F1 ring | F1 trophozoite | F1 schizont | F1 gametocyte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO `stage` e2e | 64.7 | 74.7 | 60.9 | 1.38 | 64.1 | 91.8 | 93.3 | 69.5 | 73.2 | 18.8 | 41.4 |

## Kurzfazit (`val`)

* **Deutlicher Vorsprung gegenüber `seg`:** Alle drei YOLO-Varianten schlagen Otsu + Watershed um rund +12 Prozentpunkte im F1-Score und sind auf der CPU gleichzeitig rund ein Drittel schneller.
* **Vortraining hilft bei infizierten Zellen:** `cell --scratch` hat zwar den leicht höheren Gesamt-F1 (91.6 % vs. 90.9 %), aber das vortrainierte `cell`-Modell findet deutlich mehr infizierte Zellen (**93.8 %** vs. 86.9 % Recall).
* **End-to-End (`stage`) leidet unter Klassen-Ungleichgewicht:** Bei seltenen Stadien (`schizont` 18.8 %, `gametocyte` 41.4 %) bricht die Erkennung ein, wodurch der Recall auf infizierten Zellen auf 62.2 % fällt.

## Nachtrag: Korrekturen und Nachmessung

Die folgenden Punkte korrigieren bzw. präzisieren das Kurzfazit oben. Vollständige Auswertung (inkl. Test-Split): [`analyse.md`](analyse.md), Abschnitt 6.

1. **"YOLO `cell` + Zell-CNN ist der beste Ansatz" war in dieser Datei nicht gemessen.** Die ganze Pipeline mit dem ResNet18-Zell-CNN liefert jetzt die Zahlen:
   - val: YOLO `cell` (vortr.) + CNN 75.3 % Macro-F1, Recall infiziert 90.0 %. `seg+cnn` liegt bei 64.8 % / 67.8 %, Δ +10.5 pp [+5.1, +16.1] und +22.2 pp [+15.1, +29.5].
   - Auf val ist E2E-YOLO mit **Schwellen pro Klasse** (`e2e-pc`) gleichauf (77.0 % / 90.0 %, Differenz n. s.).
   - Auf **test** (andere Kamera, Schwellen von val übernommen) bricht E2E ein: Recall infiziert 15.2 % (global) bzw. 23.8 % (pro Klasse). YOLO `cell` + CNN hält 78.9 %.
   - Die Empfehlung stimmt also, ist jetzt aber belegt und mit der Robustheit unter Domain Shift begründet, nicht mit val-Zahlen.
2. **Vortrainiert vs. scratch, jetzt mit gepaartem CI:**
   - Scratch hat den belegt höheren Lokalisierungs-F1 (+0.8 pp [+0.5, +1.1]).
   - Vortrainiert findet belegt mehr infizierte Zellen (+7.5 pp [+3.4, +11.6]).
   - Bei IoU 0.75 liefert scratch deutlich ungenauere Boxen (F1 69.0 % vs. 89.1 %). Der Vorsprung von scratch bei IoU 0.5 ist ein Artefakt der lockeren Matching-Schwelle.
3. **Geschwindigkeit:** Die ms/Bild-Werte hängen von der Hardware ab. In der Nachmessung (4-Kern-Xeon-VM) liegen `seg` bei 242 ms und YOLO bei 164–175 ms pro Bild. Das Verhältnis (YOLO ~30 % schneller) bestätigt sich.
4. **Reproduktion:** Die `seg`-Zeile wurde exakt reproduziert (F1 79.0, Recall infiziert 72.8 statt 72.5; Differenz durch Matching-Reihenfolge). Die YOLO-Werte stimmen auf ±0.1 pp. Die `yolo_meta.json` (Zellgrösse 48 px, Normalisierung) wurden aus den Trainingsargumenten der `best.pt` rekonstruiert.
