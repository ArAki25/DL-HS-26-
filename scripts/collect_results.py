"""Sammelt die Ergebnisse aller CNN-Läufe an einem Ort, damit man jede Zahl nachprüfen kann.

    python scripts/collect_results.py

Quellen (es wird nichts neu gerechnet):
- notebooks/colab_cnn_training.ipynb: gespeicherte Ausgaben von train.py und evaluate.py
- docs/architekturstudie/ergebnisse.json: Läufe von scripts/architecture_study.py

Ergebnis in docs/ergebnisse/:
- cnn_laeufe.json   Befehl, Verlauf pro Epoche und Kennzahlen mit Konfusionsmatrix pro Colab-Lauf
- uebersicht.csv    eine Zeile pro Lauf (Colab und Architekturstudie)
- aufteilung.csv    welches Bild in Train, Val oder Test ist (nur wenn die Daten vorbereitet sind)
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "ergebnisse"
NOTEBOOK = ROOT / "notebooks" / "colab_cnn_training.ipynb"
STUDY = ROOT / "docs" / "architekturstudie" / "ergebnisse.json"
CELLS = ROOT / "data" / "processed" / "cells.csv"
STAGES = ["ring", "trophozoite", "schizont", "gametocyte"]


def notebook_text(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    outputs = [o for c in cells if c["cell_type"] == "code" for o in c["outputs"]]
    return "\n".join("".join(o["text"]) for o in outputs if o["output_type"] == "stream")


def parse_colab(text):
    """Teilt die Ausgabe an den Zeilen '> python scripts/...' und liest daraus pro Lauf Verlauf und Kennzahlen."""
    runs = {}
    for block in re.split(r"^> (?=python scripts/)", text, flags=re.M)[1:]:
        command, _, body = block.partition("\n")
        command = " ".join(command.split())
        if m := re.search(r"train\.py .*--name (\S+)", command):
            history = [{"epoch": int(e), "train_loss": float(loss), "val_macro_f1": float(f1)} for e, loss, f1 in
                       re.findall(r"^Epoche +(\d+) +loss ([\d.]+) +val macro-F1 ([\d.]+)", body, flags=re.M)]
            runs[m[1]] = {"befehl": command, "parameters": int(re.search(r"\(([\d,]+) Parameter\)", body)[1].replace(",", "")),
                          "n_train": int(re.search(r"train (\d+) /", body)[1]), "history": history}
        elif m := re.search(r"evaluate\.py runs/([^/]+)/best\.pt --split (val|test)", command):
            metrics, _ = json.JSONDecoder().raw_decode(body[body.index("{"):])
            runs[m[1]][f"metrics_{m[2]}"] = metrics
    return {name: run for name, run in runs.items() if "metrics_val" in run}   # ohne den kurzen Funktionstest


def row(source, name, run, seed):
    line = {"quelle": source, "lauf": name, "seed": seed, "parameter": run["parameters"],
            "zellen_training": run["n_train"], "epochen": len(run["history"])}
    for split in ("val", "test"):
        m = run.get(f"metrics_{split}")
        cm = m and m["confusion_matrix"]
        line[f"{split}_macro_f1"] = round(m["macro_f1_present"], 4) if m else ""
        # infiziert erkannt = irgendein Stadium vorhergesagt, auch wenn es das falsche ist
        line[f"{split}_recall_infiziert"] = round(sum(sum(r[2:]) for r in cm[2:]) / sum(map(sum, cm[2:])), 4) if m else ""
        for stage in STAGES:
            line[f"{split}_f1_{stage}"] = round(m["f1_per_class"][stage], 4) if m else ""
    return line


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    colab = parse_colab(notebook_text(NOTEBOOK))
    (OUT / "cnn_laeufe.json").write_text(json.dumps(colab, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = [row("Colab", name, run, 43 if name.startswith("seed43_") else 42) for name, run in colab.items()]
    rows += [row("Architekturstudie", name, run, run["seed"]) for name, run in json.loads(STUDY.read_text(encoding="utf-8")).items()]
    with open(OUT / "uebersicht.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if CELLS.exists():
        with open(CELLS, newline="", encoding="utf-8") as f:
            split = sorted({(r["split"], r["image_id"]) for r in csv.DictReader(f)})
        with open(OUT / "aufteilung.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([("split", "image_id"), *split])
    print(f"{len(rows)} Läufe gesammelt -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
