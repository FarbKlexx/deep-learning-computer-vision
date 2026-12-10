import json
from pathlib import Path

import timm
import torch
import torch.utils.benchmark as benchmark
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from torchvision import models

from src.utils.device import get_device

OUT = Path("results/station2")
NUM_CLASSES = 397
INPUT_SIZE = (3, 224, 224)
EVAL_BATCH = 64  # wie in make_loaders


def resnet50():
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


# Teacher hat nach dem Mergen dieselbe Architektur wie vit_base
MODELS = {
    "vit_base": lambda: timm.create_model("vit_base_patch16_224", num_classes=NUM_CLASSES),
    "vit_small": lambda: timm.create_model("vit_small_patch16_224", num_classes=NUM_CLASSES),
    "vit_tiny": lambda: timm.create_model("vit_tiny_patch16_224", num_classes=NUM_CLASSES),
    "resnet50": resnet50,
}


@torch.no_grad()
def seconds_per_batch(model, batch_size, device):
    x = torch.randn(batch_size, *INPUT_SIZE, device=device)
    t0 = benchmark.Timer(stmt="model(x)", globals={"model": model, "x": x})
    m0 = t0.blocked_autorange()
    return m0.median


@torch.no_grad()
def gflops(model, device):
    x = torch.randn(1, *INPUT_SIZE, device=device)
    with FlopCounterMode(display=False) as mode:
        model(x)
    return mode.get_total_flops() / 1e9


# main-guard for macOS
if __name__ == "__main__":
    device = get_device()
    results = {}
    for name, build in MODELS.items():
        model = build().to(device).eval()
        results[name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "size_mb": sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6,
            "gflops": gflops(model, device),
            "img_per_sec": EVAL_BATCH / seconds_per_batch(model, EVAL_BATCH, device),
            "latency_ms": seconds_per_batch(model, 1, device) * 1000,
        }
        print(name, results[name])
    (OUT / "benchmark.json").write_text(json.dumps(results, indent=2))
