"""Tests für Training und Metriken (python -m pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine import (DistillationLoss, compute_metrics, expected_calibration_error,  # noqa: E402
                        fit, make_optimizer)
from src.models import SimpleCNN, build_model  # noqa: E402

NAMES = ("rbc", "leukocyte", "ring", "trophozoite", "schizont", "gametocyte")


def test_distillation_equals_hard_loss_when_alpha_zero_and_teacher_frozen():
    teacher = nn.Linear(4, 6)
    loss = DistillationLoss(teacher, nn.CrossEntropyLoss(), alpha=0.0)
    x, y, s = torch.randn(8, 4), torch.randint(0, 6, (8,)), torch.randn(8, 6)
    assert torch.allclose(loss(s, y, x), nn.CrossEntropyLoss()(s, y))
    assert not any(p.requires_grad for p in teacher.parameters())


def test_distillation_soft_term_is_zero_for_identical_logits():
    teacher = nn.Identity()
    loss = DistillationLoss(teacher, nn.CrossEntropyLoss(), alpha=1.0)
    x = torch.randn(8, 6)
    assert loss(x.clone(), torch.zeros(8, dtype=torch.long), x).abs() < 1e-6


def test_infected_metrics_and_ece():
    targets = np.array([0] * 90 + [2] * 10)
    probs = np.zeros((100, 6))
    probs[:90, 0] = 0.9
    probs[:90, 1] = 0.1
    probs[90:, 2] = 0.9
    probs[90:, 0] = 0.1
    m = compute_metrics(probs, targets, NAMES)
    assert m["infected_roc_auc"] == 1.0 and m["infected_recall_argmax"] == 1.0
    assert m["infected_sens_at_spec99"] == 1.0
    assert abs(expected_calibration_error(probs, targets) - 0.1) < 1e-9


def test_backbone_lr_groups():
    opt = make_optimizer(build_model("resnet18", 6), 1e-3, 1e-4, backbone_lr=1e-4)
    lrs = sorted(g["lr"] for g in opt.param_groups)
    assert lrs == [1e-4, 1e-3] and len(opt.param_groups[1]["params"]) == 2  # fc.weight, fc.bias


def test_fit_learns_separable_toy_problem(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(64, 3, 16, 16)
    y = torch.arange(64) % 2
    x[y == 1] += 2.0
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=16)
    model = SimpleCNN(2, width=8, depth=2)
    hist = fit(model, loader, loader, nn.CrossEntropyLoss(), ("uninfected", "infected"), epochs=5,
               lr=3e-3, warmup_epochs=1, schedule="batch", out_dir=tmp_path, device=torch.device("cpu"))
    assert hist[-1]["val_macro_f1_present"] > 0.9
    assert {"val_loss", "val_f1_per_class"} <= set(hist[0])
    assert (tmp_path / "best.pt").exists()
