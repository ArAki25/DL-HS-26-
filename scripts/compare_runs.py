"""Gepaarte Modellvergleiche und Label-Shift-Analyse auf Basis der gecachten Zellvorhersagen.

    python scripts/report.py runs/...            # erzeugt runs/<run>/preds_<split>.npz
    python scripts/compare_runs.py --out docs/erste_auswertung

1. Gepaarter Bootstrap über Bilder (dieselben gezogenen Bilder für beide Modelle):
   Differenz A - B mit 95 %-CI für Macro-F1 (vorhandene Klassen), PR-AUC infiziert und
   Recall infiziert. "belegt" heisst: das CI schliesst 0 aus.

2. Label Shift (Saerens, Latinne & Decaestecker 2002, EM-Prior-Anpassung):
   Der Test-Split hat andere Klassenanteile (Ringe 56 % statt 16 % der infizierten Zellen,
   Parasitämie doppelt so hoch). Unter der Label-Shift-Annahme p(x|y) = konstant gilt
       p_t(y|x) ∝ p_s(y|x) · π_t(y) / π_s(y).
   π_t wird per EM nur aus den *unbeschrifteten* Test-Posteriors geschätzt; Test-Labels werden
   dafür nicht verwendet (sie dienen nur der Auswertung). Als Quellprior π_s dient die
   Klassenverteilung auf val, weil die Posteriors dort kalibriert sind (ECE < 0.5 %) und die
   Modellauswahl dort stattfand. Bleibt der Gewinn klein, ist die Lücke val→test überwiegend
   Covariate Shift (Kamera/Färbung, Zellgrösse) und nicht Prior Shift.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from report import INF_IDX, image_groups, infected_recall, macro_f1_present  # noqa: E402
from src.data import CELL_CLASSES, load_cells  # noqa: E402

PAIRS = [
    ("mobilenet_pre_kd", "mobilenet_pre", "Knowledge Distillation (Student mit vs. ohne Teacher)"),
    ("resnet18_pre", "mobilenet_pre_kd", "Kapazität: Teacher vs. destillierter Student"),
    ("resnet18_pre", "simplecnn_scratch", "Transfer Learning vs. CNN von Grund auf"),
    ("resnet18_pre", "resnet18_pre_augbasic", "Augmentation: domain vs. basic"),
    ("resnet18_pre", "resnet18_pre_augnone", "Augmentation: domain vs. keine"),
    ("resnet18_pre_augbasic", "resnet18_pre_augnone", "Augmentation: basic vs. keine"),
]


def load(run, split):
    z = np.load(ROOT / "runs" / run / f"preds_{split}.npz", allow_pickle=True)
    return z["probs"], z["targets"]


def infected_pr_auc(y, probs):
    pos = np.isin(y, INF_IDX)
    if pos.all() or not pos.any():
        return np.nan
    return average_precision_score(pos, probs[:, INF_IDX].sum(1))


METRICS = {
    "macro_f1_present": lambda y, p: macro_f1_present(y, p.argmax(1)),
    "infected_pr_auc": infected_pr_auc,
    "infected_recall": lambda y, p: infected_recall(y, p.argmax(1)),
}


def paired_diff(groups, y, pa, pb, fn, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    point = fn(y, pa) - fn(y, pb)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(fn(y[idx], pa[idx]) - fn(y[idx], pb[idx]))
    diffs = np.asarray(diffs, float)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)],
            "p_a_not_better": float(np.nanmean(diffs <= 0)), "supported": bool(lo > 0 or hi < 0)}


def em_prior_shift(probs, source_prior, max_iter=1000, tol=1e-8):
    """EM nach Saerens et al. (2002). Gibt (angepasste Posteriors, geschätzter Zielprior) zurück."""
    src = np.clip(source_prior, 1e-12, None)
    prior = src.copy()
    for _ in range(max_iter):
        w = probs * (prior / src)
        w /= w.sum(1, keepdims=True)
        new = w.mean(0)
        if np.abs(new - prior).max() < tol:
            prior = new
            break
        prior = new
    return w, prior


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "erste_auswertung")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--runs", nargs="*", default=None, help="Runs für Label-Shift (Default: alle aus PAIRS)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = args.runs or sorted({r for a, b, _ in PAIRS for r in (a, b)})
    res = {"pairs": {}, "label_shift": {}}
    for split in ("val", "test"):
        groups = image_groups(load_cells(split))
        res["pairs"][split] = {}
        for a, b, desc in PAIRS:
            pa, y = load(a, split)
            pb, yb = load(b, split)
            assert np.array_equal(y, yb), "Runs mit unterschiedlicher Zellreihenfolge"
            res["pairs"][split][f"{a} vs {b}"] = {
                "desc": desc, **{m: paired_diff(groups, y, pa, pb, fn, args.bootstrap) for m, fn in METRICS.items()}}

    n = len(CELL_CLASSES)
    test_groups = image_groups(load_cells("test"))
    for run in runs:
        pv, yv = load(run, "val")
        pt, yt = load(run, "test")
        src = np.bincount(yv, minlength=n) / len(yv)
        adapted, est = em_prior_shift(pt, src)
        true = np.bincount(yt, minlength=n) / len(yt)
        res["label_shift"][run] = {
            "source_prior": src.tolist(), "estimated_test_prior": est.tolist(), "true_test_prior": true.tolist(),
            "before": {m: float(fn(yt, pt)) for m, fn in METRICS.items()},
            "after": {m: float(fn(yt, adapted)) for m, fn in METRICS.items()},
            "after_vs_before": {m: paired_diff(test_groups, yt, adapted, pt, fn, args.bootstrap)
                                for m, fn in METRICS.items()},
        }

    (args.out / "run_comparisons.json").write_text(json.dumps(res, indent=2))

    def ci(d):
        return f"{100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]{' ✓' if d['supported'] else ''}"

    lines = ["# Gepaarte Modellvergleiche", "",
             "Differenz A − B in Prozentpunkten, 95 %-CI aus gepaartem Bootstrap über Bilder "
             f"({args.bootstrap} Ziehungen). ✓ = CI schliesst 0 aus.", ""]
    for split in ("val", "test"):
        lines += [f"## {split}", "", "| Vergleich | A − B | Δ Macro-F1 | Δ PR-AUC inf. | Δ Recall inf. |",
                  "|---|---|---|---|---|"]
        for k, d in res["pairs"][split].items():
            lines.append(f"| {d['desc']} | {k} | {ci(d['macro_f1_present'])} | {ci(d['infected_pr_auc'])} "
                         f"| {ci(d['infected_recall'])} |")
        lines.append("")
    lines += ["## Label Shift auf test (EM-Prior-Anpassung, ohne Test-Labels)", "",
              "| Run | Ring-Anteil inf. geschätzt / wahr | Infiziert-Anteil geschätzt / wahr | Macro-F1 vorher → nachher | "
              "Δ [95 %-CI] | Recall inf. vorher → nachher |", "|---|---|---|---|---|---|"]
    ring = CELL_CLASSES.index("ring")
    for run, d in res["label_shift"].items():
        e, t = np.array(d["estimated_test_prior"]), np.array(d["true_test_prior"])
        lines.append(
            f"| {run} | {100 * e[ring] / e[INF_IDX].sum():.0f} % / {100 * t[ring] / t[INF_IDX].sum():.0f} % "
            f"| {100 * e[INF_IDX].sum():.1f} % / {100 * t[INF_IDX].sum():.1f} % "
            f"| {100 * d['before']['macro_f1_present']:.1f} → {100 * d['after']['macro_f1_present']:.1f} "
            f"| {ci(d['after_vs_before']['macro_f1_present'])} "
            f"| {100 * d['before']['infected_recall']:.1f} → {100 * d['after']['infected_recall']:.1f} |")
    (args.out / "run_comparisons.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
