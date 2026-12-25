"""Capture PyTorch profiler traces for a set of open-source model architectures.

Models are built from their published architectures with random weights:
the network can't fetch pretrained checkpoints here, and weight values do
not change which operators run or their shapes, so the traces show the same
work. Each trace profiles several inference iterations after warm-up runs.

    python scripts/capture.py --out traces/            # every model x config
    python scripts/capture.py --models resnet18 --batch 1 --threads 4
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import torch


def vision(name: str):
    import torchvision.models as tvm

    def build(batch: int):
        model = getattr(tvm, name)(weights=None)
        return model, {"x": torch.randn(batch, 3, 224, 224)}
    return build


def text(config_name: str, model_name: str, seq: int = 128, **cfg):
    def build(batch: int):
        import transformers
        config = getattr(transformers, config_name)(**cfg)
        model = getattr(transformers, model_name)(config)
        ids = torch.randint(0, config.vocab_size, (batch, seq))
        if config_name == "T5Config":
            return model, {"input_ids": ids, "decoder_input_ids": ids}
        return model, {"input_ids": ids}
    return build


MODELS = {
    "resnet18": vision("resnet18"),
    "resnet50": vision("resnet50"),
    "mobilenet_v3_small": vision("mobilenet_v3_small"),
    "efficientnet_b0": vision("efficientnet_b0"),
    "convnext_tiny": vision("convnext_tiny"),
    "vit_b_16": vision("vit_b_16"),
    "bert_base": text("BertConfig", "BertModel"),
    "distilbert": text("DistilBertConfig", "DistilBertModel"),
    "gpt2": text("GPT2Config", "GPT2Model"),
    "t5_small": text("T5Config", "T5Model", d_model=512, d_ff=2048, num_layers=6, num_heads=8),
}


def capture(name: str, batch: int, threads: int, out: Path, warmup: int, iters: int) -> dict:
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    model, inputs = MODELS[name](batch)
    model.eval()
    from torch.profiler import ProfilerActivity, profile
    with torch.inference_mode():
        for _ in range(warmup):
            model(**inputs)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            start = time.perf_counter()
            for _ in range(iters):
                model(**inputs)
            elapsed = time.perf_counter() - start
    path = out / f"{name}_b{batch}_t{threads}.json"
    prof.export_chrome_trace(str(path))
    return {"model": name, "batch": batch, "threads": threads, "iters": iters,
            "ms_per_iter": 1e3 * elapsed / iters, "trace": path.name}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="traces")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--batch", nargs="+", type=int, default=[1, 4, 16])
    p.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=3)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, batch, threads in itertools.product(a.models, a.batch, a.threads):
        info = capture(name, batch, threads, out, a.warmup, a.iters)
        info["torch"] = torch.__version__
        manifest.append(info)
        print(f"{info['trace']:<40} {info['ms_per_iter']:9.2f} ms/iter", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
