"""Arithmetic ground truth and split construction. The model never imports this module."""

from dataclasses import dataclass
from itertools import combinations_with_replacement, product

import numpy as np
import torch


@dataclass
class Examples:
    inputs: torch.Tensor   # [number of examples, 2]
    targets: torch.Tensor  # [number of examples]


def ground_truth(inputs: torch.Tensor, task: str) -> torch.Tensor:
    a, b = inputs.unbind(dim=1)
    if task == "add":
        return a + b
    if task == "multiply":
        return a * b
    raise ValueError(f"Unknown task {task!r}")


def make_splits(task: str, radius: int, split_seed: int) -> dict[str, Examples]:
    """Split integer grid coordinates before scaling them to floating point."""
    if radius < 2:
        raise ValueError("grid radius must be at least 2")
    ticks = range(-radius, radius + 1)
    groups = list(combinations_with_replacement(ticks, 2))
    order = np.random.default_rng(split_seed).permutation(len(groups))
    train_end = 7 * len(groups) // 10
    val_end = train_end + 15 * len(groups) // 100

    def dataset(pairs):
        inputs = torch.tensor(pairs, dtype=torch.float64) / radius
        return Examples(inputs, ground_truth(inputs, task))

    splits = {}
    for name, indices in (
        ("train", order[:train_end]),
        ("validation", order[train_end:val_end]),
        ("test", order[val_end:]),
    ):
        pairs = []
        for idx in indices:
            a, b = groups[idx]
            pairs.append((a, b))
            if a != b:
                pairs.append((b, a))
        splits[name] = dataset(pairs)

    outer_ticks = range(-2 * radius, 2 * radius + 1)
    outer_pairs = [(a, b) for a, b in product(outer_ticks, repeat=2)
                   if abs(a) > radius or abs(b) > radius]
    splits["extrapolation"] = dataset(outer_pairs)
    return splits
