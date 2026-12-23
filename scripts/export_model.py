"""Exportiert ein Zell-Modell für den Einsatz auf dem Smartphone und misst die Kosten.

    python scripts/export_model.py runs/<name>/best.pt
    python scripts/export_model.py runs/<name>/best.pt --no-onnx --threads 1

Misst auf der CPU (so wie auf einem Smartphone ohne GPU):
    Parameter, Grösse der Gewichte (MB, FP32), MACs pro Zelle, Latenz in ms pro Zelle
    (Batch 1 und Batch 64, Median aus --runs Durchläufen), optional ONNX-Datei und -Latenz.

Für ONNX braucht es zusätzlich: pip install onnx onnxscript onnxruntime

Schreibt export.json (und model.onnx) neben den Checkpoint. Für den Bericht: ein kleines
Modell lohnt sich nur, wenn es bei klar weniger Kosten fast gleich gut ist; diese Datei
liefert die Kosten-Seite, metrics_val.json die Güte.
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import count_parameters, load_checkpoint  # noqa: E402


def count_macs(model, x):
    """Multiply-Accumulate-Operationen von Conv2d und Linear (dominiert bei CNNs)."""
    macs = []

    def hook(module, inp, out):
        if isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
            macs.append(out.numel() // out.shape[0] * k)
        elif isinstance(module, nn.Linear):
            macs.append(module.in_features * module.out_features)

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()
    return int(sum(macs))


@torch.no_grad()
def latency_ms(fn, x, runs, warmup=10):
    """Median-Latenz pro Zelle in ms."""
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000 / len(x))


def state_dict_mb(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell() / 2 ** 20


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--threads", type=int, default=None, help="CPU-Threads (Smartphone: 1-4)")
    p.add_argument("--no-onnx", action="store_true")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    model, ckpt = load_checkpoint(args.checkpoint, "cpu")
    size = ckpt["img_size"]
    x1, x64 = torch.randn(1, 3, size, size), torch.randn(64, 3, size, size)

    out = {"model": ckpt["model"], "task": ckpt["task"], "img_size": size,
           "parameters": count_parameters(model), "weights_mb_fp32": round(state_dict_mb(model), 2),
           "macs_per_cell": count_macs(model, x1), "threads": torch.get_num_threads(),
           "latency_ms_per_cell_bs1": latency_ms(model, x1, args.runs),
           "latency_ms_per_cell_bs64": latency_ms(model, x64, max(args.runs // 5, 5))}

    if not args.no_onnx:
        onnx_path = args.checkpoint.parent / "model.onnx"
        try:
            torch.onnx.export(model, x1, onnx_path, input_names=["image"], output_names=["logits"],
                              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                              dynamo=False)
            out["onnx_mb"] = round(onnx_path.stat().st_size / 2 ** 20, 2)
            try:
                import onnxruntime as ort
                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                run = lambda x: sess.run(None, {"image": x.numpy()})  # noqa: E731
                out["onnx_latency_ms_per_cell_bs1"] = latency_ms(run, x1, args.runs)
                with torch.no_grad():
                    ref = model(x1).numpy()
                out["onnx_max_abs_diff"] = float(np.abs(run(x1)[0] - ref).max())
            except ImportError:
                out["onnx_note"] = "onnxruntime nicht installiert, nur Export"
        except Exception as e:  # Export ist optional, die Messung oben bleibt gültig
            out["onnx_error"] = f"{type(e).__name__}: {e}"

    (args.checkpoint.parent / "export.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
