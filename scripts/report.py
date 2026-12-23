"""Gesamtauswertung der Zell-Modelle für den Bericht (Tabellen, Abbildungen, Konfidenzintervalle).

    python scripts/report.py runs/resnet18_pre runs/mobilenet_pre runs/simplecnn_scratch ...
    python scripts/report.py runs/* --out docs/erste_auswertung --bootstrap 1000

Pro Modell auf val UND test (test erst, wenn alle Entscheidungen auf val getroffen sind):
    * Zell-Ebene: Macro-F1 (vorhandene Klassen), F1 pro Klasse, Balanced Accuracy,
      infiziert ja/nein (ROC-AUC, PR-AUC, Sensitivität bei 95/99 % Spezifität), ECE
    * 95 %-CI aus Bootstrap über *Bilder* (Zellen eines Bildes sind nicht unabhängig)
    * Ausstrich-Ebene ohne eigenes Netz (Multiple Instance Learning über Zellvorhersagen):
      Bild positiv, wenn max P(infiziert) >= t (t auf val gewählt), Parasitämie-Fehler,
      Stadien vorhanden ja/nein (Max-Aggregation)
    * Domain-Shift-Lücke val -> test
Abbildungen: Lernkurven, Konfusionsmatrizen, Reliability-Diagramm, PR-Kurven val/test.
Grundlage sind die annotierten Boxen (Klassifikation isoliert); die ganze Kette mit
Segmentierung bzw. YOLO misst scripts/compare_detection.py.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve,  # noqa: E402
                             roc_auc_score)
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import CELL_CLASSES, STAGES, CellDataset, cell_transform, load_cells  # noqa: E402
from src.engine import compute_metrics, get_device, predict  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

INF_IDX = [CELL_CLASSES.index(s) for s in STAGES]


def cell_predictions(run, split, device, batch_size=256, workers=3):
    """Wahrscheinlichkeiten pro Zelle, gecacht als preds_<split>.npz im Run-Ordner."""
    cache = run / f"preds_{split}.npz"
    df = load_cells(split)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if len(z["probs"]) == len(df):
            return df, z["probs"], z["targets"]
    model, ckpt = load_checkpoint(run / "best.pt", device)
    ds = CellDataset(df, ckpt["task"], cell_transform(ckpt["img_size"]))
    probs, targets = predict(model, DataLoader(ds, batch_size, num_workers=workers), device)
    np.savez_compressed(cache, probs=probs, targets=targets)
    return df, probs, targets


def image_groups(df):
    codes, uniques = pd.factorize(df["image_id"])
    return [np.flatnonzero(codes == k) for k in range(len(uniques))]


def bootstrap_ci(groups, fn, n_boot, seed=0):
    """95 %-CI einer Metrik fn(idx) durch Ziehen ganzer Bilder mit Zurücklegen."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(np.concatenate([groups[i] for i in pick])))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def macro_f1_present(y, p):
    present = np.unique(y)
    return f1_score(y, p, labels=present, average="macro", zero_division=0)


def infected_recall(y, p):
    pos = np.isin(y, INF_IDX)
    return float(np.isin(p[pos], INF_IDX).mean()) if pos.any() else np.nan


def smear_level(df, probs, targets, threshold=None):
    """MIL über Zellvorhersagen: Ausstrich positiv, wenn max P(infiziert) >= threshold."""
    p_inf = probs[:, INF_IDX].sum(1)
    rows = []
    for image_id, idx in df.groupby("image_id").indices.items():
        y, pr = targets[idx], probs[idx]
        row = {"image_id": image_id, "gt_pos": bool(np.isin(y, INF_IDX).any()),
               "score": float(p_inf[idx].max()),
               "gt_parasitemia": float(np.isin(y, INF_IDX).mean()),
               "pred_parasitemia": float(np.isin(pr.argmax(1), INF_IDX).mean()),
               "pred_parasitemia_soft": float(p_inf[idx].mean())}
        for s, k in zip(STAGES, INF_IDX):
            row[f"gt_{s}"] = bool((y == k).any())
            row[f"pred_{s}"] = bool((pr.argmax(1) == k).any())
        rows.append(row)
    sm = pd.DataFrame(rows)
    out = {"n_images": len(sm), "share_positive": float(sm.gt_pos.mean())}
    if sm.gt_pos.nunique() == 2:
        out["auc"] = float(roc_auc_score(sm.gt_pos, sm.score))
    if threshold is None:  # auf val: Youden-optimale Schwelle
        grid = np.unique(sm.score)
        j = [((sm.score >= t) & sm.gt_pos).sum() / max(sm.gt_pos.sum(), 1)
             + ((sm.score < t) & ~sm.gt_pos).sum() / max((~sm.gt_pos).sum(), 1) for t in grid]
        threshold = float(grid[int(np.argmax(j))])
    pos = sm.score >= threshold
    out.update({"threshold": threshold,
                "sensitivity": float((pos & sm.gt_pos).sum() / max(sm.gt_pos.sum(), 1)),
                "specificity": float((~pos & ~sm.gt_pos).sum() / max((~sm.gt_pos).sum(), 1))
                if (~sm.gt_pos).any() else None,
                "parasitemia_mae_pp": float((sm.pred_parasitemia - sm.gt_parasitemia).abs().mean() * 100),
                "parasitemia_bias_pp": float((sm.pred_parasitemia - sm.gt_parasitemia).mean() * 100),
                "stage_presence_f1": {s: float(f1_score(sm[f"gt_{s}"], sm[f"pred_{s}"], zero_division=0))
                                      for s in STAGES}})
    out["stage_presence_macro_f1"] = float(np.mean(list(out["stage_presence_f1"].values())))
    return out


def evaluate_run(run, device, n_boot):
    ckpt_cfg = json.loads((run / "config.json").read_text())
    res = {"run": run.name, "model": ckpt_cfg["model"], "pretrained": ckpt_cfg.get("pretrained"),
           "augment": ckpt_cfg.get("augment"), "teacher": ckpt_cfg.get("teacher"),
           "parameters": ckpt_cfg.get("parameters"),
           "normalization": (ckpt_cfg.get("normalization") or {}).get("method")}
    hist = json.loads((run / "history.json").read_text())
    res["epochs_trained"] = len(hist)
    res["best_epoch"] = int(np.argmax([h.get("val_macro_f1_present", h["val_macro_f1"]) for h in hist])) + 1
    res["seconds_per_epoch"] = float(np.mean([h["seconds"] for h in hist]))
    smear_thr = None
    for split in ("val", "test"):
        df, probs, targets = cell_predictions(run, split, device)
        m = compute_metrics(probs, targets, CELL_CLASSES)
        preds = probs.argmax(1)
        groups = image_groups(df)
        m["macro_f1_present_ci95"] = bootstrap_ci(groups, lambda i: macro_f1_present(targets[i], preds[i]), n_boot)
        m["infected_recall_ci95"] = bootstrap_ci(groups, lambda i: infected_recall(targets[i], preds[i]), n_boot)
        m["smear"] = smear_level(df, probs, targets, smear_thr)
        smear_thr = m["smear"]["threshold"]  # Schwelle von val auf test übernehmen
        res[split] = m
    return res


# --------------------------------------------------------------------------- Abbildungen

def plot_learning_curves(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for run in runs:
        h = json.loads((run / "history.json").read_text())
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], label=run.name)
        axes[1].plot(ep, [r.get("val_loss", np.nan) for r in h], label=run.name)
        axes[2].plot(ep, [r.get("val_macro_f1_present", r["val_macro_f1"]) for r in h], label=run.name)
    for ax, t in zip(axes, ("Train-Loss (Balanced Sampler, Augmentation)", "Val-Loss (Originalverteilung)",
                            "Val Macro-F1 (vorhandene Klassen)")):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("Epoche")
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=130)
    plt.close(fig)


def plot_confusions(run, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, split in zip(axes, ("val", "test")):
        z = np.load(run / f"preds_{split}.npz")
        cm = confusion_matrix(z["targets"], z["probs"].argmax(1), labels=range(len(CELL_CLASSES)))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(6), CELL_CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(6), [f"{c} (n={n})" for c, n in zip(CELL_CLASSES, cm.sum(1))])
        for i in range(6):
            for j in range(6):
                if cm[i, j]:
                    ax.text(j, i, f"{norm[i, j]:.2f}\n{cm[i, j]}", ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xlabel("Vorhersage")
        ax.set_ylabel("Wahr")
        ax.set_title(f"{run.name}, {split} (Zeilen normiert)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"confusion_{run.name}.png", dpi=130)
    plt.close(fig)


def plot_pr_and_calibration(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for run in runs:
        for split, ls in (("val", "-"), ("test", "--")):
            z = np.load(run / f"preds_{split}.npz")
            y = np.isin(z["targets"], INF_IDX)
            prec, rec, _ = precision_recall_curve(y, z["probs"][:, INF_IDX].sum(1))
            axes[0 if split == "val" else 1].plot(rec, prec, ls, label=run.name)
    for ax, s in zip(axes[:2], ("val", "test")):
        ax.set_title(f"Infiziert ja/nein, PR-Kurve ({s})", fontsize=10)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    bins = np.linspace(0, 1, 11)
    for run in runs:
        z = np.load(run / "preds_val.npz")
        conf, correct = z["probs"].max(1), z["probs"].argmax(1) == z["targets"]
        mids, accs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 20:
                mids.append(conf[m].mean())
                accs.append(correct[m].mean())
        axes[2].plot(mids, accs, "o-", label=run.name, ms=3)
    axes[2].plot([0, 1], [0, 1], "k:", lw=1)
    axes[2].set_title("Reliability-Diagramm (val, Top-1)", fontsize=10)
    axes[2].set_xlabel("Konfidenz")
    axes[2].set_ylabel("Genauigkeit")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "pr_calibration.png", dpi=130)
    plt.close(fig)


def pct(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:.1f}"


def write_markdown(results, out):
    L = ["# Zell-Klassifikation: Ergebnisse", "",
         "Klassifikation auf den annotierten Boxen (ohne Segmentierungsfehler). Werte in %. "
         "95 %-CI aus Bootstrap über Bilder. Schwellen (Ausstrich-Ebene) auf val gewählt.", ""]
    for split in ("val", "test"):
        L += [f"## Zell-Ebene, {split}", "",
              "| Run | Param. | Macro-F1 vorh. [95 %-CI] | Bal. Acc. | " + " | ".join(f"F1 {c}" for c in CELL_CLASSES)
              + " | Recall inf. [95 %-CI] | Prec. inf. | PR-AUC inf. | Sens@99 %Spez | ECE |",
              "|---|---|---|---|" + "---|" * len(CELL_CLASSES) + "---|---|---|---|---|"]
        for r in results:
            m = r[split]
            ci, ci2 = m["macro_f1_present_ci95"], m["infected_recall_ci95"]
            f1 = " | ".join(pct(m["f1_per_class"][c]) if c not in m["missing_classes"] else "n/a"
                            for c in CELL_CLASSES)
            L.append(f"| {r['run']} | {r['parameters'] / 1e6:.2f} M | {pct(m['macro_f1_present'])} "
                     f"[{pct(ci[0])}, {pct(ci[1])}] | {pct(m['balanced_accuracy'])} | {f1} | "
                     f"{pct(m.get('infected_recall_argmax'))} [{pct(ci2[0])}, {pct(ci2[1])}] | "
                     f"{pct(m.get('infected_precision_argmax'))} | {pct(m.get('infected_pr_auc'))} | "
                     f"{pct(m.get('infected_sens_at_spec99'))} | {pct(m['ece'])} |")
        L.append("")
    L += ["## Domain Shift: Lücke val → test", "",
          "| Run | Augmentation | Macro-F1 val | Macro-F1 test | Δ | PR-AUC inf. val | PR-AUC inf. test | Δ |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results:
        a, b = r["val"], r["test"]
        L.append(f"| {r['run']} | {r['augment']} | {pct(a['macro_f1_present'])} | {pct(b['macro_f1_present'])} | "
                 f"{(b['macro_f1_present'] - a['macro_f1_present']) * 100:+.1f} | {pct(a.get('infected_pr_auc'))} | "
                 f"{pct(b.get('infected_pr_auc'))} | "
                 f"{(b.get('infected_pr_auc', 0) - a.get('infected_pr_auc', 0)) * 100:+.1f} |")
    L += ["", "## Ausstrich-Ebene (MIL über Zellvorhersagen, ohne eigenes Netz)", "",
          "| Run | Split | AUC | Sensitivität | Spezifität | Parasitämie-MAE (pp) | Bias (pp) | "
          "Stadien vorhanden, Macro-F1 |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        for split in ("val", "test"):
            s = r[split]["smear"]
            L.append(f"| {r['run']} | {split} | {pct(s.get('auc'))} | {pct(s['sensitivity'])} | "
                     f"{pct(s['specificity'])} | {s['parasitemia_mae_pp']:.2f} | {s['parasitemia_bias_pp']:+.2f} | "
                     f"{pct(s['stage_presence_macro_f1'])} |")
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "erste_auswertung")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--confusion", nargs="*", default=None, help="Runs mit Konfusionsmatrix (Default: alle)")
    args = p.parse_args()

    runs = [r for r in args.runs if (r / "best.pt").exists()]
    args.out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    results = []
    for run in runs:
        print(f"Werte aus: {run.name}")
        results.append(evaluate_run(run, device, args.bootstrap))
    (args.out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    plot_learning_curves(runs, args.out)
    plot_pr_and_calibration(runs, args.out)
    for run in runs:
        if args.confusion is None or run.name in args.confusion:
            plot_confusions(run, args.out)
    print(write_markdown(results, args.out))


if __name__ == "__main__":
    main()
