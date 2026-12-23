"""Prüft die gespeicherten Ergebnisse: Stimmen die Kennzahlen mit den Konfusionsmatrizen überein, und
stehen im Notebook dieselben Zahlen wie in den Ausgaben der Läufe? (python -m pytest tests)"""
import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
COLAB = json.loads((ROOT / "docs/ergebnisse/cnn_laeufe.json").read_text(encoding="utf-8"))
STUDY = json.loads((ROOT / "docs/architekturstudie/ergebnisse.json").read_text(encoding="utf-8"))
FIRST = {r["run"]: {"metrics_val": r["val"], "metrics_test": r["test"]} for r in
         json.loads((ROOT / "docs/erste_auswertung/results.json").read_text(encoding="utf-8"))}
METRICS = {f"{name}-{split}": run[f"metrics_{split}"] for source in (COLAB, STUDY, FIRST)
           for name, run in source.items() for split in ("val", "test") if f"metrics_{split}" in run}


@pytest.mark.parametrize("name", METRICS)
def test_metrics_follow_from_confusion_matrix(name):
    m = METRICS[name]
    cm = np.array(m["confusion_matrix"])
    assert cm.sum() == (5917 if name.endswith("-test") else 12101)   # jede Zelle genau einmal
    f1 = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
    assert f1 == pytest.approx(list(m["f1_per_class"].values()))
    assert f1[cm.sum(1) > 0].mean() == pytest.approx(m["macro_f1_present"])
    assert np.trace(cm) / cm.sum() == pytest.approx(m["accuracy"])


def test_notebook_uses_the_same_numbers():
    cells = json.loads((ROOT / "notebooks/DL_HS26_Malaria_Dokumentation.ipynb").read_text(encoding="utf-8"))["cells"]
    source = next(s for c in cells if "CM_VAL = {" in (s := "".join(c["source"])))
    for variable, split in (("CM_VAL", "val"), ("CM_TEST", "test")):
        matrices = ast.literal_eval(re.search(rf"^{variable} = (\{{.*?^\}})", source, flags=re.M | re.S)[1])
        assert matrices == {n: r[f"metrics_{split}"]["confusion_matrix"] for n, r in COLAB.items() if f"metrics_{split}" in r}
    curves = ast.literal_eval(re.search(r"^VERLAUF = (\{.*?^\})", source, flags=re.M | re.S)[1])
    assert curves == {n: [[h["train_loss"], h["val_macro_f1"]] for h in COLAB[n]["history"]] for n in curves}
