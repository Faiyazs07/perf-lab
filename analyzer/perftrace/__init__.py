"""Analyze PyTorch profiler traces (Chrome trace JSON).

Loads the CPU operator events, rebuilds the call tree, and reports where time
goes: per-operator totals, idle gaps between operators, and operators that
are limited by memory bandwidth rather than compute.
"""
from .trace import Op, Trace, load

__all__ = ["Op", "Trace", "load"]
