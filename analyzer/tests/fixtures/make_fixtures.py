#!/usr/bin/env python3
"""Regenerate the small real traces used by the tests (needs torch).

    python3 tests/fixtures/make_fixtures.py

tiny_cnn.json: one forward pass of a 3-layer CNN on a 1x3x16x16 input,
profiled with record_shapes=True, as perftrace expects.
"""
from pathlib import Path

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(8 * 16 * 16, 10),
    ).eval()
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        model(x)  # warm-up outside the profile
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            model(x)
    prof.export_chrome_trace(str(HERE / "tiny_cnn.json"))


if __name__ == "__main__":
    main()
