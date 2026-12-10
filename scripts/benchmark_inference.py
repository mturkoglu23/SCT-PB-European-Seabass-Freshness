from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.profiler import ProfilerActivity, profile


HERE = Path(__file__).resolve()
RESEARCH = HERE.parents[6]
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from image_only_85 import ROOT as BACKBONE_ROOT, factory  # noqa: E402
from sct_model import SelectiveTransport  # noqa: E402


OUT = HERE.parents[1] / "tables" / "computational_cost.json"


def load_backbone(alias: str, fold: int = 1) -> torch.nn.Module:
    model, _, _ = factory(alias, pretrained=False)
    path = BACKBONE_ROOT / "training" / "checkpoints" / alias / f"fold_{fold}" / "weights.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def parameter_count(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def profiler_flops(model: torch.nn.Module, x: torch.Tensor) -> int:
    model = model.cpu().eval()
    x = x.cpu()
    with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
        model(x)
    return int(sum(event.flops for event in prof.key_averages() if event.flops))


def benchmark(model: torch.nn.Module, x: torch.Tensor, device: torch.device, warmup: int = 100, repeats: int = 500) -> dict:
    model = model.to(device).eval()
    x = tuple(item.to(device) for item in x) if isinstance(x, tuple) else x.to(device)
    run = (lambda: model(*x)) if isinstance(x, tuple) else (lambda: model(x))
    if device.type == "cuda":
        torch.cuda.empty_cache()
    with torch.inference_mode():
        for _ in range(warmup):
            run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            run()
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
    values = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "sd_ms": float(values.std(ddof=1)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "warmup": warmup,
        "repeats": repeats,
        "batch_size": int((x[0] if isinstance(x, tuple) else x).shape[0]),
        "preprocessing_included": False,
    }


def benchmark_head(device: torch.device, repeats: int = 10000) -> dict:
    head = SelectiveTransport("sct_pair_bias").double().to(device).eval()
    path = RESEARCH / "sct_fusion" / "checkpoints" / "sct_pair_bias" / "fold_1" / "weights.pt"
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    p_e = torch.softmax(torch.randn(1, 4, dtype=torch.float64, device=device), 1)
    p_c = torch.softmax(torch.randn(1, 4, dtype=torch.float64, device=device), 1)

    class Wrapper(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, packed):
            return self.module(packed[:, :4], packed[:, 4:])

    return benchmark(Wrapper(head), torch.cat([p_e, p_c], 1), device, warmup=200, repeats=repeats)


def main() -> None:
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    aliases = {"EfficientNetV2-S": ("v2s_384", 384), "ConvNeXt-Tiny": ("convnext_320", 320)}
    models = {}
    rows = {}
    for name, (alias, size) in aliases.items():
        model = load_backbone(alias)
        total, trainable = parameter_count(model)
        x = torch.randn(1, 3, size, size)
        flops = profiler_flops(model, x)
        rows[name] = {
            "input": f"{size} × {size}",
            "parameters": total,
            "trainable_parameters": trainable,
            "profiler_counted_flops": flops,
            "profiler_counted_gflops": flops / 1e9,
            "cpu": benchmark(model, x, torch.device("cpu")),
        }
        if torch.cuda.is_available():
            rows[name]["gpu"] = benchmark(model, x, torch.device("cuda"))
        models[name] = (model.cpu(), x)

    head = SelectiveTransport("sct_pair_bias").double()
    head_total, head_trainable = parameter_count(head)
    rows["SCT-PB decision module"] = {
        "input": "two posterior vectors",
        "raw_allocated_parameters": head_total,
        "effective_parameters": head.effective_parameters,
        "trainable_parameters": head.effective_parameters,
        "profiler_counted_flops": None,
        "profiler_counted_gflops": None,
        "cpu": benchmark_head(torch.device("cpu")),
    }
    if torch.cuda.is_available():
        rows["SCT-PB decision module"]["gpu"] = benchmark_head(torch.device("cuda"))

    class CompleteSCT(torch.nn.Module):
        def __init__(self, efficient, convnext, decision):
            super().__init__()
            self.efficient = efficient
            self.convnext = convnext
            self.decision = decision

        def forward(self, x_e, x_c):
            p_e = self.efficient(x_e).softmax(1).double()
            p_c = self.convnext(x_c).softmax(1).double()
            return self.decision(p_e, p_c)

    decision = SelectiveTransport("sct_pair_bias").double()
    decision.load_state_dict(torch.load(RESEARCH / "sct_fusion" / "checkpoints" / "sct_pair_bias" / "fold_1" / "weights.pt", map_location="cpu", weights_only=True), strict=True)
    complete = CompleteSCT(models["EfficientNetV2-S"][0], models["ConvNeXt-Tiny"][0], decision).eval()
    complete_cpu = benchmark(complete, (models["EfficientNetV2-S"][1], models["ConvNeXt-Tiny"][1]), torch.device("cpu"))
    complete_gpu = benchmark(complete, (models["EfficientNetV2-S"][1], models["ConvNeXt-Tiny"][1]), torch.device("cuda")) if torch.cuda.is_available() else None
    rows["Complete two-backbone SCT-PB"] = {
        "input": "384 × 384 and 320 × 320",
        "raw_allocated_parameters": sum(rows[name]["parameters"] for name in aliases) + head_total,
        "effective_parameters": sum(rows[name]["parameters"] for name in aliases) + head.effective_parameters,
        "profiler_counted_flops": sum(rows[name]["profiler_counted_flops"] for name in aliases),
        "profiler_counted_gflops": sum(rows[name]["profiler_counted_gflops"] for name in aliases),
        "cpu": complete_cpu,
        "gpu": complete_gpu,
    }

    payload = {
        "protocol": "Fold-1 trained checkpoints; FP32 backbones; batch size 1; cuDNN benchmark mode enabled and held fixed; 100 warm-up and 500 independently synchronized timed repetitions; decision module uses float64 as implemented; preprocessing and host-to-device transfer excluded. Complete-system latency is measured directly through a single wrapper that executes both backbones and SCT-PB sequentially; it is not computed by summing component means.",
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "hardware": {
            "cpu": "Intel Core i9-14900K",
            "cpu_threads_used": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "models": rows,
        "flop_note": "Profiler-counted multiply-add FLOPs; normalization, activation, indexing, and several elementwise operations may not be counted.",
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
