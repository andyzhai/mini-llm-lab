"""Full-batch training with an inspectable forward, backward and update step."""

from dataclasses import asdict, dataclass
import math
import platform

import numpy as np
import torch

from .data import Examples, make_splits
from .evaluate import score
from .model import TinyRegressor, equations


@dataclass(frozen=True)
class Config:
    task: str = "add"
    hidden: int = 0
    activation: str = "tanh"
    init: str = "uniform"
    optimizer: str = "sgd"
    learning_rate: float = 0.1
    steps: int = 400
    log_every: int = 20
    seed: int = 7
    split_seed: int = 17
    grid_radius: int = 10


def parameters(model):
    return {name: p.detach().tolist() for name, p in model.named_parameters()}


def trace_example(model, inputs, target=None):
    """Trace one example through the same forward method used in training."""
    inputs = inputs.detach().clone().requires_grad_(True)
    stages = {}
    prediction = model(inputs, trace=stages)
    record = {"inputs": inputs.detach().tolist()}
    record.update({name: value.detach().tolist() for name, value in stages.items()})
    if target is not None:
        loss = (prediction - target).square()
        # These derivatives are for one example's squared error before averaging.
        nodes = {"inputs": inputs, **stages, **dict(model.named_parameters())}
        gradients = torch.autograd.grad(loss, tuple(nodes.values()))
        record.update(target=target.item(), squared_error=loss.item(),
                      gradients={k: g.tolist() for k, g in zip(nodes, gradients)})
    return record


def history_row(step, model, train, validation):
    with torch.no_grad():
        row = {"step": step, "train_mse": score(model, train)[0]["mse"],
               "validation_mse": score(model, validation)[0]["mse"]}
        for name, parameter in model.named_parameters():
            for index in np.ndindex(tuple(parameter.shape)):
                suffix = ",".join(str(i) for i in index)
                row[f"{name}[{suffix}]"] = parameter[index].item()
    if not all(math.isfinite(value) for value in row.values()):
        raise FloatingPointError(f"Nonfinite loss or parameter at step {step}. Try a smaller learning rate.")
    return row


def train(config: Config):
    if config.steps < 1 or config.log_every < 1:
        raise ValueError("steps and log-every must be positive")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("learning rate must be positive and finite")
    if config.optimizer not in ("sgd", "adam"):
        raise ValueError(f"Unknown optimizer {config.optimizer!r}")

    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    splits = make_splits(config.task, config.grid_radius, config.split_seed)
    train_set, validation = splits["train"], splits["validation"]
    model = TinyRegressor(config.hidden, config.activation, config.init)
    optimizer_type = torch.optim.SGD if config.optimizer == "sgd" else torch.optim.Adam
    optimizer = optimizer_type(model.parameters(), lr=config.learning_rate)

    first_update = {"before": parameters(model),
                    "example_before_update": trace_example(model, train_set.inputs[0], train_set.targets[0])}
    history = [history_row(0, model, train_set, validation)]
    for step in range(1, config.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(train_set.inputs)
        loss = (prediction - train_set.targets).square().mean()
        loss.backward()
        if step == 1:
            first_update["batch_mse"] = loss.item()
            first_update["batch_gradients"] = {name: p.grad.tolist() for name, p in model.named_parameters()}
        optimizer.step()
        if step == 1:
            first_update["after"] = parameters(model)
        if step == 1 or step % config.log_every == 0 or step == config.steps:
            history.append(history_row(step, model, train_set, validation))

    # The step budget is fixed up front. Only now score the two holdouts.
    metrics = {}
    predictions = []
    for name, examples in splits.items():
        metrics[name], outputs = score(model, examples)
        predictions.extend(prediction_rows(name, examples, outputs))
    report = {
        "config": asdict(config),
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "numpy": np.__version__, "dtype": "float64", "device": "cpu", "threads": 1},
        "first_update": first_update,
        "final_parameters": parameters(model),
        "learned_equations": equations(model),
        "metrics": metrics,
    }
    return report, history, predictions


def prediction_rows(split: str, examples: Examples, outputs):
    for (a, b), target, prediction in zip(examples.inputs.tolist(), examples.targets.tolist(), outputs.tolist()):
        yield {"split": split, "a": a, "b": b, "target": target, "prediction": prediction}


def restore_model(report):
    config = report["config"]
    model = TinyRegressor(config["hidden"], config["activation"])
    model.load_state_dict({name: torch.tensor(value, dtype=torch.float64)
                           for name, value in report["final_parameters"].items()})
    return model.eval()
