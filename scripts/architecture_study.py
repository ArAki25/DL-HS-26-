"""Architekturstudie: Wie wirken Tiefe, Breite und Dropout beim eigenen SimpleCNN?

    python scripts/architecture_study.py            # ca. 4 Stunden auf 4 CPU-Kernen
    python scripts/architecture_study.py --only depth_3 basis

Jeder Lauf ändert genau eine Eigenschaft gegenüber der Basis (4 Blöcke, 32 Kanäle im ersten
Block, Dropout 0.3). Bedingungen wie in der Parameterstudie: 20 % der Trainingsbilder,
10 Epochen, ausgewertet auf dem ganzen Val-Set. Die Basis läuft mit drei Seeds: Der Seed ändert
Startgewichte, Reihenfolge und Auswahl der Bilder und zeigt damit, wie gross der Zufall ist.
Das Test-Set wird nicht benutzt.

Fertige Läufe werden übersprungen. Ergebnis: docs/architekturstudie/ergebnisse.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "architekturstudie" / "ergebnisse.json"
RUNS = {
    "basis": [],
    "depth_3": ["--depth", "3"],
    "depth_5": ["--depth", "5"],
    "width_16": ["--width", "16"],
    "dropout_0": ["--dropout", "0"],
    "basis_seed43": ["--seed", "43"],
    "basis_seed44": ["--seed", "44"],
    "width_64": ["--width", "64"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(RUNS), default=list(RUNS))
    args = p.parse_args()
    for name in args.only:
        run_dir = ROOT / "runs" / f"arch_{name}"
        if not (run_dir / "confusion_val.png").exists():
            # Ausgewertet wird danach mit evaluate.py, weil train.py auch Val auf 20 % verkleinert
            subprocess.run([sys.executable, "scripts/train.py", "--task", "stage", "--model", "simplecnn",
                            "--fraction", "0.2", "--epochs", "10", "--amp",
                            "--name", run_dir.name, *RUNS[name]], cwd=ROOT, check=True)
            subprocess.run([sys.executable, "scripts/evaluate.py", str(run_dir / "best.pt"), "--split", "val"],
                           cwd=ROOT, check=True)
        results = json.loads(OUT.read_text()) if OUT.exists() else {}
        config = json.loads((run_dir / "config.json").read_text())
        results[name] = {
            "aenderung": " ".join(RUNS[name]) or "-",
            **{k: config[k] for k in ("parameters", "seed", "epochs", "fraction", "batch_size", "lr", "n_train")},
            "metrics_val": json.loads((run_dir / "metrics_val.json").read_text()),
            "history": json.loads((run_dir / "history.json").read_text()),
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"FERTIG {name}: Macro-F1 {results[name]['metrics_val']['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
