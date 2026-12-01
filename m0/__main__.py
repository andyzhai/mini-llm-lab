import argparse
import json
from pathlib import Path

import torch

from .artifacts import save_run
from .experiment import Config, restore_model, trace_example, train


def main():
    parser = argparse.ArgumentParser(description="M0 numerical learning experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train", help="Train from scratch and save the evidence")
    run.add_argument("--out", type=Path, required=True, help="New directory for this run")
    run.add_argument("--task", choices=("add", "multiply"), required=True)
    run.add_argument("--hidden", type=int, default=Config.hidden, help="Hidden units (0 gives a linear readout)")
    run.add_argument("--activation", choices=("tanh", "relu"), default=Config.activation)
    run.add_argument("--init", choices=("uniform", "zeros"), default=Config.init)
    run.add_argument("--optimizer", choices=("sgd", "adam"), default=Config.optimizer)
    run.add_argument("--learning-rate", type=float, default=Config.learning_rate)
    run.add_argument("--steps", type=int, default=Config.steps)
    run.add_argument("--log-every", type=int, default=Config.log_every)
    run.add_argument("--seed", type=int, default=Config.seed, help="Parameter initialization seed")
    run.add_argument("--split-seed", type=int, default=Config.split_seed)
    run.add_argument("--grid-radius", type=int, default=Config.grid_radius,
                     help="Number of grid intervals between 0 and 1 (at least 2)")
    inspect = commands.add_parser("inspect", help="Trace a prediction from a saved run")
    inspect.add_argument("directory", type=Path)
    inspect.add_argument("a", type=float)
    inspect.add_argument("b", type=float)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "inspect":
        report = json.loads((args["directory"] / "report.json").read_text(encoding="utf-8"))
        model = restore_model(report)
        inputs = torch.tensor([args["a"], args["b"]], dtype=torch.float64)
        print("\n".join(report["learned_equations"]))
        print(json.dumps(trace_example(model, inputs), indent=2))
        return
    out = args.pop("out")
    if out.exists():
        parser.error(f"Choose a new run directory. {out} already exists.")
    try:
        report, history, predictions = train(Config(**args))
        save_run(out, report, history, predictions)
    except (ValueError, FloatingPointError, FileExistsError) as error:
        parser.error(str(error))
    print("\n".join(report["learned_equations"]))
    for name, metrics in report["metrics"].items():
        print(f"{name:14} n={metrics['count']:4d}  MSE={metrics['mse']:.6g}  MAE={metrics['mae']:.6g}")
    print(f"Saved run to {out}")


if __name__ == "__main__":
    main()
