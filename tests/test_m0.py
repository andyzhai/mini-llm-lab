from dataclasses import replace
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from m0.data import make_splits
from m0.evaluate import score
from m0.experiment import Config, restore_model, train
from m0.model import TinyRegressor


@pytest.mark.parametrize("radius", [2, 10])
def test_splits_cover_the_grid_and_keep_reversed_pairs_together(radius):
    splits = make_splits("multiply", radius, split_seed=17)
    groups = {}
    for name, examples in splits.items():
        inputs = examples.inputs
        torch.testing.assert_close(examples.targets, inputs[:, 0] * inputs[:, 1])
        pairs = [(round(a * radius), round(b * radius)) for a, b in inputs.tolist()]
        assert len(pairs) == len(set(pairs))
        assert set(pairs) == {(b, a) for a, b in pairs}
        groups[name] = set(pairs)

    for left, right in combinations(groups.values(), 2):
        assert left.isdisjoint(right)
    ticks = range(-radius, radius + 1)
    assert groups["train"] | groups["validation"] | groups["test"] == set(product(ticks, repeat=2))
    outer = range(-2 * radius, 2 * radius + 1)
    assert groups["extrapolation"] == set(product(outer, repeat=2)) - set(product(ticks, repeat=2))


def test_split_seed_independent_of_task_and_init():
    first = make_splits("add", 5, 11)
    second = make_splits("multiply", 5, 11)
    for name in first:
        assert torch.equal(first[name].inputs, second[name].inputs)
        torch.testing.assert_close(first[name].targets, first[name].inputs.sum(dim=1))
    other = make_splits("add", 5, 12)
    assert set(map(tuple, first["train"].inputs.tolist())) != set(map(tuple, other["train"].inputs.tolist()))


def test_first_sgd_step_matches_analytic_full_batch_gradient():
    config = Config(steps=1)
    report, history, _ = train(config)
    first = report["first_update"]
    examples = make_splits("add", config.grid_radius, config.split_seed)["train"]
    x, y = examples.inputs.numpy(), examples.targets.numpy()
    w = np.array(first["before"]["readout.weight"])
    b = np.array(first["before"]["readout.bias"])
    residual = (x @ w.T).ravel() + b - y
    dw = 2 * (residual @ x)[None, :] / len(y)
    db = 2 * residual.mean()
    np.testing.assert_allclose(history[0]["train_mse"], np.mean(residual**2))
    np.testing.assert_allclose(first["batch_gradients"]["readout.weight"], dw)
    np.testing.assert_allclose(first["batch_gradients"]["readout.bias"], db)
    np.testing.assert_allclose(first["after"]["readout.weight"], w - config.learning_rate * dw)
    np.testing.assert_allclose(first["after"]["readout.bias"], b - config.learning_rate * db)


def test_backprop_through_tanh_matches_finite_differences():
    model = TinyRegressor(hidden=2)
    x = torch.tensor([[0.3, -0.7]], dtype=torch.float64, requires_grad=True)
    named_parameters = dict(model.named_parameters())

    def squared_error(inputs, *weights):
        params = dict(zip(named_parameters, weights))
        prediction = torch.func.functional_call(model, params, (inputs,))
        return (prediction + 0.21).square().mean()

    assert torch.autograd.gradcheck(squared_error, (x, *named_parameters.values()))


def test_training_repeats_with_same_seed_and_changes_with_different_init_seed():
    config = Config(task="multiply", hidden=2, activation="relu", steps=4, log_every=3)
    report, history, predictions = train(config)
    assert [row["step"] for row in history] == [0, 1, 3, 4]
    assert (report, history, predictions) == train(config)
    other, _, _ = train(replace(config, seed=config.seed + 1))
    assert other["first_update"]["before"] != report["first_update"]["before"]


@pytest.mark.parametrize("run_name", ["add-linear", "multiply-linear", "multiply-tanh", "multiply-zero"])
def test_saved_weights_reproduce_metrics(run_name):
    directory = Path(__file__).resolve().parents[1] / "experiments" / "m0" / run_name
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    model = restore_model(report)
    config = Config(**report["config"])
    splits = make_splits(config.task, config.grid_radius, config.split_seed)
    for name, examples in splits.items():
        metrics, _ = score(model, examples)
        for key, value in metrics.items():
            assert value == pytest.approx(report["metrics"][name][key], rel=1e-9, abs=1e-15)
