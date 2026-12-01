"""Score predictions against labels supplied by a dataset."""

import torch

from .data import Examples


@torch.no_grad()
def score(model, examples: Examples) -> tuple[dict, torch.Tensor]:
    predictions = model(examples.inputs)
    errors = predictions - examples.targets
    return {
        "count": len(errors),
        "mse": errors.square().mean().item(),
        "mae": errors.abs().mean().item(),
        "max_abs_error": errors.abs().max().item(),
    }, predictions
