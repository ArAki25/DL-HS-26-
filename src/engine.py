"""Training, Evaluation und Metriken, für Single-Label (Zellen) und Multi-Label (Ausstriche).

    from src.engine import fit, predict, compute_metrics, DistillationLoss, seed_everything
"""
import json
import math
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)
from tqdm.auto import tqdm

# Bei kleinen Teilmengen (--fraction) fehlen seltene Klassen in val -> sonst Warnung pro Epoche
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device, multilabel=False, criterion=None, return_loss=False):
    """Wahrscheinlichkeiten (N x K) und Ziele für einen ganzen DataLoader.

    return_loss=True: zusätzlich der mittlere Loss (criterion) über den Loader.
    """
    model.eval()
    probs, targets, total, n = [], [], 0.0, 0
    for x, y in loader:
        logits = model(x.to(device))
        if return_loss and criterion is not None:
            total += criterion(logits, y.to(device)).item() * len(x)
            n += len(x)
        probs.append((torch.sigmoid(logits) if multilabel else torch.softmax(logits, 1)).cpu())
        targets.append(y)
    out = torch.cat(probs).numpy(), torch.cat(targets).numpy()
    return (*out, total / max(n, 1)) if return_loss else out


def compute_metrics(probs, targets, class_names, multilabel=False):
    """Accuracy allein ist hier wertlos (>95 % gesunde Zellen), deshalb Macro-F1 als Hauptmetrik."""
    if multilabel:
        preds = (probs >= 0.5).astype(int)
        m = {
            "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
            "exact_match": accuracy_score(targets, preds),
            "f1_per_class": dict(zip(class_names, f1_score(targets, preds, average=None,
                                                           zero_division=0).tolist())),
        }
        present = [k for k in range(targets.shape[1]) if 0 < targets[:, k].sum() < len(targets)]
        if present:
            m["macro_auc"] = roc_auc_score(targets[:, present], probs[:, present], average="macro")
        return _to_float(m)

    preds = probs.argmax(1)
    labels = list(range(len(class_names)))
    m = {
        "macro_f1": f1_score(targets, preds, labels=labels, average="macro", zero_division=0),
        "accuracy": accuracy_score(targets, preds),
        "balanced_accuracy": balanced_accuracy_score(targets, preds),
        "f1_per_class": dict(zip(class_names, f1_score(targets, preds, labels=labels, average=None,
                                                       zero_division=0).tolist())),
        "confusion_matrix": confusion_matrix(targets, preds, labels=labels).tolist(),
    }
    # Fehlt eine Klasse im Split ganz (z. B. Leukozyten im offiziellen Test-Set), zieht sie
    # macro_f1 mit F1 = 0 runter. macro_f1_present mittelt nur über vorhandene Klassen.
    present = sorted(set(np.unique(targets).tolist()))
    m["macro_f1_present"] = f1_score(targets, preds, labels=present, average="macro", zero_division=0)
    m["missing_classes"] = [class_names[k] for k in labels if k not in present]
    if len(class_names) == 2 and len(np.unique(targets)) == 2:
        m["roc_auc"] = roc_auc_score(targets, probs[:, 1])
    m.update(infected_metrics(probs, targets, class_names))
    m["ece"] = expected_calibration_error(probs, targets)
    return _to_float(m)


INFECTED_NAMES = ("ring", "trophozoite", "schizont", "gametocyte", "infected")


def infected_metrics(probs, targets, class_names):
    """Klinische Sicht: infiziert ja/nein, auch für das 6-Klassen-Modell.

    P(infiziert) = Summe der Wahrscheinlichkeiten aller Parasitenstadien. Berichtet werden
    schwellenunabhängig ROC-AUC und Average Precision (PR-AUC, aussagekräftiger bei ~3 %
    Positiven) und die Sensitivität bei fester Spezifität (95 %, 99 %).
    """
    idx = [k for k, n in enumerate(class_names) if n in INFECTED_NAMES]
    y = np.isin(targets, idx).astype(int)
    if not idx or y.min() == y.max():
        return {}
    score = probs[:, idx].sum(1)
    fpr, tpr, _ = roc_curve(y, score)
    out = {"infected_roc_auc": roc_auc_score(y, score),
           "infected_pr_auc": average_precision_score(y, score),
           "infected_recall_argmax": float(np.isin(probs.argmax(1), idx)[y == 1].mean()),
           "infected_precision_argmax": float(y[np.isin(probs.argmax(1), idx)].mean())
           if np.isin(probs.argmax(1), idx).any() else 0.0}
    for spec in (0.95, 0.99):
        ok = fpr <= 1 - spec
        out[f"infected_sens_at_spec{int(spec * 100)}"] = float(tpr[ok].max()) if ok.any() else 0.0
    return out


def expected_calibration_error(probs, targets, n_bins=15):
    """ECE der Top-1-Konfidenz (Guo et al. 2017). Nur Single-Label."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == targets).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def _to_float(m):
    return {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in m.items()}


def seed_everything(seed):
    """random, numpy und torch (inkl. CUDA) seeden, damit Läufe reproduzierbar sind."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id):
    """Eigener, aber reproduzierbarer Seed pro DataLoader-Worker (für random/numpy)."""
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


class DistillationLoss(nn.Module):
    """Knowledge Distillation (Hinton et al. 2015) für Single-Label-Klassifikation.

    loss = alpha * T^2 * KL(softmax(t/T) || softmax(s/T)) + (1 - alpha) * hard_loss(s, y)

    T^2 hält die Gradienten des weichen Terms in derselben Grössenordnung wie den harten Term.
    Der Teacher bekommt exakt denselben (augmentierten) Batch wie der Student. Achtung: Mit
    dem Balanced Sampler sieht auch der Teacher die verschobene Klassenverteilung; seine
    Soft Targets sind auf die Originalverteilung kalibriert, der harte Term nicht. Das ist
    gewollt (der Student lernt die Ähnlichkeitsstruktur zwischen Stadien vom Teacher).
    """

    def __init__(self, teacher, hard_loss, alpha=0.5, temperature=4.0):
        super().__init__()
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.hard_loss, self.alpha, self.T = hard_loss, alpha, temperature

    def forward(self, student_logits, targets, x):
        with torch.no_grad():
            teacher_logits = self.teacher(x)
        soft = F.kl_div(F.log_softmax(student_logits / self.T, 1),
                        F.softmax(teacher_logits / self.T, 1), reduction="batchmean")
        return self.alpha * self.T ** 2 * soft + (1 - self.alpha) * self.hard_loss(student_logits, targets)


def make_optimizer(model, lr, weight_decay, backbone_lr=None):
    """AdamW. Mit backbone_lr bekommt alles ausser dem Klassifikationskopf eine kleinere LR
    (sinnvoll beim Feintuning vortrainierter Modelle, sonst zerstört lr=1e-3 die Merkmale)."""
    if backbone_lr is None:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    head_names = ("fc.", "classifier.", "head.")
    head, backbone = [], []
    for name, p in model.named_parameters():
        (head if name.startswith(head_names) else backbone).append(p)
    return torch.optim.AdamW([{"params": backbone, "lr": backbone_lr},
                              {"params": head, "lr": lr}], weight_decay=weight_decay)


def fit(model, train_loader, val_loader, criterion, class_names, epochs=20, lr=1e-3,
        weight_decay=1e-4, multilabel=False, device=None, out_dir=None, checkpoint_extra=None,
        backbone_lr=None, warmup_epochs=0, patience=None, amp=False, select_metric=None):
    """Trainiert mit AdamW + (Warmup +) Cosine-LR und speichert das beste Modell.

    select_metric: Val-Metrik für die Modellauswahl. Standard: 'macro_f1_present' für
    Zellen (fehlt eine Klasse in val, zählt sie nicht als F1 = 0), 'macro_f1' für Ausstriche.
    patience: Early Stopping nach so vielen Epochen ohne Verbesserung (None = aus).
    In out_dir landen best.pt und history.json (inkl. Val-Loss und F1 pro Klasse).
    """
    device = device or get_device()
    select_metric = select_metric or ("macro_f1" if multilabel else "macro_f1_present")
    distill = isinstance(criterion, DistillationLoss)
    model.to(device)
    criterion.to(device)
    optimizer = make_optimizer(model, lr, weight_decay, backbone_lr)
    steps = max(len(train_loader), 1)
    warmup_steps = warmup_epochs * steps
    total_steps = epochs * steps

    def lr_lambda(step):  # pro Batch: linearer Warmup, danach Cosine auf 0
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    val_criterion = (criterion.hard_loss if distill else criterion)
    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    history, best, since_best = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"Epoche {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y, x) if distill else criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(x)
            n += len(x)

        probs, targets, val_loss = predict(model, val_loader, device, multilabel,
                                           criterion=val_criterion, return_loss=True)
        val = compute_metrics(probs, targets, class_names, multilabel)
        row = {"epoch": epoch, "train_loss": total / max(n, 1), "val_loss": val_loss,
               "val_macro_f1": val["macro_f1"],
               "val_macro_f1_present": val.get("macro_f1_present", val["macro_f1"]),
               "val_f1_per_class": val["f1_per_class"],
               "lr": optimizer.param_groups[-1]["lr"], "seconds": round(time.time() - start, 1)}
        history.append(row)
        score = val.get(select_metric, val["macro_f1"])
        print(f"Epoche {epoch:3d}  loss {row['train_loss']:.4f}  val loss {val_loss:.4f}  "
              f"val {select_metric} {score:.4f}  ({row['seconds']} s)")

        if score > best:
            best, since_best = score, 0
            if out_dir:
                torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                            "select_metric": select_metric, "val_score": score,
                            "class_names": list(class_names), **(checkpoint_extra or {})},
                           out_dir / "best.pt")
        else:
            since_best += 1
        if out_dir:
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if patience and since_best >= patience:
            print(f"Early Stopping: {patience} Epochen ohne Verbesserung.")
            break
    return history
