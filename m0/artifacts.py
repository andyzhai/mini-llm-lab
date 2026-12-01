"""Persist numeric evidence and create headless Matplotlib figures."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_plots(directory, history, title):
    steps = [row["step"] for row in history]
    loss = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(loss)
    axis = loss.subplots()
    for name, color in (("train", "#186588"), ("validation", "#bc5426")):
        values = [row[f"{name}_mse"] for row in history]
        axis.plot(steps, np.maximum(values, 1e-32), label=name.title(), color=color)
    axis.set(yscale="log", xlabel="Optimizer step", ylabel="Mean squared error",
             title=f"{title} | Learning curve")
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    loss.savefig(directory / "loss.png", dpi=140)

    weights = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(weights)
    parameter_names = [key for key in history[0] if "[" in key]
    groups = list(dict.fromkeys(key.split("[")[0] for key in parameter_names))
    axes = weights.subplots(len(groups) // 2, 2, squeeze=False, sharex=True)
    for group, axis in zip(groups, axes.flat):
        columns = [key for key in parameter_names if key.startswith(group + "[")]
        for column in columns:
            axis.plot(steps, [row[column] for row in history], label=column[len(group):])
        axis.set_title(group, fontsize=10)
        axis.grid(alpha=0.2)
        if len(columns) <= 8:
            axis.legend(fontsize=7, ncols=min(len(columns), 4))
    weights.supxlabel("Optimizer step")
    weights.supylabel("Parameter value")
    weights.suptitle(f"{title} | Learned parameters")
    weights.savefig(directory / "weights.png", dpi=140)


def save_run(out: Path, report, history, predictions):
    if out.exists():
        raise FileExistsError(f"Choose a new run directory. {out} already exists.")
    out.parent.mkdir(parents=True, exist_ok=True)
    config = report["config"]
    width = config["hidden"]
    architecture = f"{width} {config['activation']} units" if width else "linear"
    title = f"{config['task'].capitalize()} ({architecture})"
    with TemporaryDirectory(dir=out.parent) as temp:
        bundle = Path(temp) / "run"
        bundle.mkdir()
        (bundle / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_csv(bundle / "history.csv", history)
        write_csv(bundle / "predictions.csv", predictions)
        save_plots(bundle, history, title)
        bundle.rename(out)
