"""Datensatzanalyse auf den Rohbildern: Abbildungen und Kennzahlen für die Dokumentation.

    python scripts/analyze_dataset.py        # nach download_data.py und prepare_data.py

Schreibt docs/datenanalyse/*.png und docs/datenanalyse/kennzahlen.json. Das Notebook zeigt
diese Dateien an und braucht deshalb die Rohbilder (2.3 GB) nicht.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import (CELL_CLASSES, NORMALIZATION_FILE, STAGES, assign_splits,  # noqa: E402
                      load_annotations)
from src.stain import StainNormalizer, _foreground_stats  # noqa: E402

OUT = ROOT / "docs" / "datenanalyse"
SPLITS = ("train", "val", "test")
SPLIT_COLORS = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
CELL_COLORS = {"rbc": "#4c9be8", "leukocyte": "#9b59b6", "ring": "#e67e22", "trophozoite": "#e41a1c",
               "schizont": "#111111", "gametocyte": "#00a087", "difficult": "#999999"}


def image_stats(job):
    """Helligkeit des Hintergrunds und mittlere Zellfarbe (LAB), roh und normalisiert."""
    image_id, path, normalizer = job
    raw = Image.open(path).convert("RGB").reduce(4)
    row = {"image_id": image_id}
    for name, img in (("roh", raw), ("normalisiert", normalizer(raw))):
        a = np.asarray(img, dtype=np.float32)
        lum = a.mean(2)
        row[f"hintergrund_{name}"] = float(np.median(lum[lum >= np.percentile(lum, 80)]))
        # Gleiche Definition von "Zelle" wie in der Normalisierung (src/stain.py)
        for channel, value in zip(("L", "a", "b"), _foreground_stats(img)[0]):
            row[f"zelle_{channel}_{name}"] = float(value)
    return row


def plot_examples(ann, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, split, title in zip(axes, ("train", "test"), ("Training", "Test (andere Kamera)")):
        part = ann[ann.split == split]
        infected = part[part.category.isin(STAGES)].groupby("image_id").category.agg(["nunique", "size"])
        # Typisch volles Bild (ab 50 Zellen) mit möglichst vielen verschiedenen Stadien
        infected = infected[infected.index.map(part.groupby("image_id").size()) >= 50]
        image_id = infected.sort_values(["nunique", "size"], ascending=False).index[0]
        objs = part[part.image_id == image_id]
        ax.imshow(Image.open(objs.image_path.iloc[0]).convert("RGB"))
        for o in objs.itertuples():
            ax.add_patch(Rectangle((o.c0, o.r0), o.c1 - o.c0, o.r1 - o.r0, fill=False,
                                   ec=CELL_COLORS[o.category], lw=1 if o.category == "rbc" else 2.5))
        n = int(objs.category.isin(STAGES).sum())
        ax.set_title(f"{title}: {len(objs)} markierte Zellen, davon {n} infiziert", fontsize=12)
        ax.axis("off")
    fig.legend(handles=[Line2D([], [], color=c, lw=3, label=k) for k, c in CELL_COLORS.items()],
               loc="lower center", ncol=len(CELL_COLORS), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=110, pil_kwargs={"quality": 88})
    plt.close(fig)


def plot_per_image(per_image, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.5))
    bins = [0, 1, 2, 3, 4, 5, 8, 100]
    labels = ["0", "1", "2", "3", "4", "5–7", "8+"]
    x = np.arange(len(labels))
    for k, s in enumerate(SPLITS):
        part = per_image[per_image.split == s]
        counts = np.histogram(part.n_infected, bins)[0] / len(part) * 100
        a.bar(x + (k - 1) * 0.27, counts, 0.27, label=f"{s} ({len(part)} Bilder)", color=SPLIT_COLORS[s])
        share = [(part[st] > 0).mean() * 100 for st in STAGES]
        b.bar(np.arange(4) + (k - 1) * 0.27, share, 0.27, color=SPLIT_COLORS[s])
    a.set_xticks(x, labels)
    a.set(title="Infizierte Zellen pro Bild", xlabel="Anzahl infizierter Zellen", ylabel="Anteil der Bilder (%)")
    b.set_xticks(range(4), STAGES)
    b.set(title="In wie vielen Bildern kommt ein Stadium vor?", ylabel="Anteil der Bilder (%)")
    for ax in (a, b):
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)
    a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_shift(stats, rbc, path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    kw = dict(density=True, histtype="stepfilled", alpha=0.45)
    for s in ("train", "test"):
        part, c = stats[stats.split == s], SPLIT_COLORS[s]
        for ax, col, bins in ((axes[0], "hintergrund", np.linspace(100, 256, 40)),
                              (axes[1], "zelle_L", np.linspace(20, 90, 40)),
                              (axes[2], "zelle_b", np.linspace(-45, 15, 40))):
            ax.hist(part[f"{col}_roh"], bins, color=c, label=f"{s}, roh", **kw)
            ax.hist(part[f"{col}_normalisiert"], bins, color=c, density=True, histtype="step", lw=2,
                    label=f"{s}, normalisiert")
        axes[3].hist(rbc[rbc.split == s].size_px, np.linspace(50, 200, 50), color=c, label=s, **kw)
    axes[0].set(title="Helligkeit des Hintergrunds", xlabel="Mittelwert RGB", ylabel="Dichte")
    axes[1].set(title="Helligkeit der Zellen", xlabel="L in LAB (0 = schwarz)")
    axes[2].set(title="Farbton der Zellen", xlabel="b in LAB (negativ = blau, positiv = gelb)")
    axes[3].set(title="Grösse der roten Blutkörperchen (Box)", xlabel="Pixel im Originalbild")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def compare_splits(ann):
    """Klassenanteile in val: unser Split (nach Bild) gegen StratifiedGroupKFold (nach Bild und Klasse)."""
    pool = ann[(ann.official_split == "training") & (ann.category != "difficult")]
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)  # 1/7 = 14.3 %, nahe an 15 %
    _, idx = next(folds.split(pool, pool.category, groups=pool.image_id))
    ours, strat = pool[pool.split == "val"], pool.iloc[idx]
    share = lambda d: d.category.value_counts(normalize=True).reindex(CELL_CLASSES, fill_value=0) * 100  # noqa: E731
    table = pd.DataFrame({"alle Trainingsbilder (%)": share(pool), "unser Val-Split (%)": share(ours),
                          "stratifiziert (%)": share(strat), "Zellen unser Val": ours.category.value_counts(),
                          "Zellen stratifiziert": strat.category.value_counts()})
    return table.fillna(0).round(3), int(ours.image_id.nunique()), int(strat.image_id.nunique())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()
    if not NORMALIZATION_FILE.exists():
        sys.exit(f"{NORMALIZATION_FILE} fehlt. Zuerst: python scripts/prepare_data.py")
    OUT.mkdir(parents=True, exist_ok=True)

    ann = load_annotations()
    ann["split"] = ann["image_id"].map(assign_splits(ann))
    plot_examples(ann, OUT / "beispielbilder.jpg")

    cells = ann[ann.category != "difficult"]
    per_image = (cells.groupby(["image_id", "split"]).category.value_counts().unstack(fill_value=0)
                 .reset_index())
    per_image["n_infected"] = per_image[list(STAGES)].sum(axis=1)
    plot_per_image(per_image, OUT / "pro_bild.png")

    normalizer = StainNormalizer.load(NORMALIZATION_FILE)
    jobs = [(i, g.image_path.iloc[0], normalizer) for i, g in ann.groupby("image_id", sort=True)]
    with ProcessPoolExecutor(args.workers) as pool:
        stats = pd.DataFrame(pool.map(image_stats, jobs, chunksize=8))
    stats["split"] = stats.image_id.map(ann.drop_duplicates("image_id").set_index("image_id").split)
    rbc = cells[cells.category == "rbc"].copy()
    rbc["size_px"] = np.sqrt((rbc.r1 - rbc.r0) * (rbc.c1 - rbc.c0))
    plot_shift(stats, rbc, OUT / "kamera_unterschied.png")

    table, n_ours, n_strat = compare_splits(ann)
    summary = {
        "infizierte_zellen_pro_bild": per_image.groupby("split").n_infected.describe().round(2).to_dict("index"),
        "anteil_bilder_ohne_infektion": per_image.groupby("split").n_infected.agg(lambda s: (s == 0).mean()).round(3).to_dict(),
        "zellen_pro_bild_median": cells.groupby(["split", "image_id"]).size().groupby("split").median().to_dict(),
        "bild_median": stats.drop(columns="image_id").groupby("split").median().round(1).to_dict("index"),
        "rbc_groesse_median": rbc.groupby("split").size_px.median().round(1).to_dict(),
        "split_vergleich": table.to_dict("index"),
        "split_vergleich_bilder": {"unser": n_ours, "stratifiziert": n_strat},
    }
    (OUT / "kennzahlen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nFertig: {OUT}")


if __name__ == "__main__":
    main()
