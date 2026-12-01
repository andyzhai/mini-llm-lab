"""A task-independent network taking two real numbers and returning one real number."""

import torch
from torch import nn


class TinyRegressor(nn.Module):
    def __init__(self, hidden: int = 0, activation: str = "tanh", init: str = "uniform"):
        super().__init__()
        if hidden < 0:
            raise ValueError("hidden width must be nonnegative")
        if activation not in ("tanh", "relu"):
            raise ValueError(f"Unknown activation {activation!r}")
        self.activation = activation
        self.hidden = nn.Linear(2, hidden, dtype=torch.float64) if hidden else None
        self.readout = nn.Linear(hidden or 2, 1, dtype=torch.float64)
        if init == "zeros":
            for parameter in self.parameters():
                nn.init.zeros_(parameter)
        elif init != "uniform":
            raise ValueError(f"Unknown initialization {init!r}")

    def forward(self, inputs: torch.Tensor, *, trace: dict | None = None) -> torch.Tensor:
        features = inputs
        if self.hidden is not None:
            z = self.hidden(inputs)
            features = torch.tanh(z) if self.activation == "tanh" else torch.relu(z)
            if trace is not None:
                trace["hidden_pre_activation"] = z
                trace["hidden_activation"] = features
        prediction = self.readout(features).squeeze(-1)
        if trace is not None:
            trace["prediction"] = prediction
        return prediction


def equations(model: TinyRegressor) -> list[str]:
    """Render the actual learned affine maps, rounding only for display."""
    def affine(layer, row, names):
        terms = [f"{w.item():+.8g}*{name}" for w, name in zip(layer.weight[row], names)]
        terms.append(f"{layer.bias[row].item():+.8g}")
        return " ".join(terms).lstrip("+")

    names = ["a", "b"]
    lines = []
    if model.hidden is not None:
        units = [f"h{i}" for i in range(model.hidden.out_features)]
        for row, unit in enumerate(units):
            expression = affine(model.hidden, row, names)
            lines.append(f"{unit} = {model.activation}({expression})")
        names = units
    lines.append(f"prediction = {affine(model.readout, 0, names)}")
    return lines
