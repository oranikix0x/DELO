#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument(
        "--expansion-batches",
        type=int,
        nargs="+",
        default=[100, 250, 500, 1000, 2000],
    )
    parser.add_argument(
        "--wm-update-weights",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--train-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--score", choices=["final", "best"], default="final")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/delo_cumulative_grid"),
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Skip runs that were already completed. This is enabled by default; "
            "use --no-resume to rerun every configuration from scratch."
        ),
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_known_args()


def validate(args: argparse.Namespace) -> None:
    if not args.train_file.exists():
        raise FileNotFoundError(args.train_file)
    if args.epochs <= 0 or args.train_size <= 0 or args.batch_size <= 0:
        raise ValueError("epochs, train size, and batch size must be positive.")
    if any(value <= 1 for value in args.expansion_batches):
        raise ValueError("Every expansion duration must exceed one batch.")
    if any(not 0 <= value <= 1 for value in args.wm_update_weights):
        raise ValueError("WM update weights must lie in [0, 1].")

    total_batches = args.epochs * math.ceil(args.train_size / args.batch_size)
    too_large = [value for value in args.expansion_batches if value > total_batches]
    if too_large:
        raise ValueError(
            f"Expansion durations {too_large} exceed total training batches "
            f"({total_batches})."
        )


def safe(value: float | int) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def read_score(path: Path, mode: str) -> tuple[float, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No history rows in {path}")
    normal = np.asarray([float(row["normal_val_mse"]) for row in rows])
    des = np.asarray([float(row["scheduled_val_mse"]) for row in rows])
    if mode == "best":
        return float(normal.min()), float(des.min())
    return float(normal[-1]), float(des[-1])


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_previous_results(
    path: Path,
) -> dict[tuple[int, float, int], dict[str, str]]:
    """Load results saved before an interrupted grid-search process."""
    if not path.exists():
        return {}

    previous: dict[tuple[int, float, int], dict[str, str]] = {}
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (
                    int(row["expansion_batches"]),
                    float(row["wm_update_weight"]),
                    int(row["seed"]),
                )
                previous[key] = row
    except (KeyError, TypeError, ValueError, csv.Error) as error:
        print(
            f"Warning: could not read existing results from {path}: {error}. "
            "Run directories will be checked instead.",
            file=sys.stderr,
            flush=True,
        )
        return {}
    return previous


def history_is_complete(path: Path, expected_epochs: int) -> bool:
    """Return True only when a history file appears to contain every epoch."""
    if not path.exists():
        return False
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return False

    if len(rows) < expected_epochs:
        return False

    # Most training histories contain one row per epoch. If an epoch column is
    # available, also verify that training reached the final epoch (supporting
    # both zero-based and one-based epoch numbering).
    if rows and "epoch" in rows[0]:
        try:
            last_epoch = max(int(float(row["epoch"])) for row in rows)
        except (KeyError, TypeError, ValueError):
            return False
        if last_epoch < expected_epochs - 1:
            return False

    return True


def aggregate(
    rows: list[dict[str, object]],
    durations: list[int],
    weights: list[float],
    metric: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = np.full((len(durations), len(weights)), np.nan)
    stds = np.full_like(means, np.nan)
    counts = np.zeros_like(means, dtype=int)
    for i, duration in enumerate(durations):
        for j, weight in enumerate(weights):
            values = [
                float(row[metric])
                for row in rows
                if row["status"] == "ok"
                and int(row["expansion_batches"]) == duration
                and math.isclose(
                    float(row["wm_update_weight"]),
                    weight,
                    abs_tol=1e-12,
                )
            ]
            if values:
                means[i, j] = float(np.mean(values))
                stds[i, j] = float(np.std(values))
                counts[i, j] = len(values)
    return means, stds, counts


def save_heatmap(
    means: np.ndarray,
    stds: np.ndarray,
    counts: np.ndarray,
    durations: list[int],
    weights: list[float],
    title: str,
    path: Path,
) -> None:
    if not np.isfinite(means).any():
        return

    displayed = np.log10(np.maximum(means, np.finfo(float).tiny))
    fig, ax = plt.subplots(
        figsize=(max(8, 1.6 * len(weights)), max(6, len(durations)))
    )
    image = ax.imshow(displayed, origin="lower", aspect="auto")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("log10(validation MSE)")

    ax.set_xticks(range(len(weights)), [f"{value:g}" for value in weights])
    ax.set_yticks(range(len(durations)), [str(value) for value in durations])
    ax.set_xlabel("WM update weight (0 = Adam, 1 = WM)")
    ax.set_ylabel("Batches required to reach full domain")
    ax.set_title(title)

    midpoint = float((np.nanmin(displayed) + np.nanmax(displayed)) / 2)
    for i in range(len(durations)):
        for j in range(len(weights)):
            mean = means[i, j]
            if not np.isfinite(mean):
                label = "failed"
            elif counts[i, j] == 1:
                label = f"{mean:.3e}"
            else:
                label = f"{mean:.3e}\n±{stds[i, j]:.1e}"
            colour = (
                "white"
                if np.isfinite(displayed[i, j]) and displayed[i, j] < midpoint
                else "black"
            )
            ax.text(
                j, i, label,
                ha="center", va="center", fontsize=8, color=colour
            )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args, forwarded = parse_args()
    validate(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = args.output_dir / "runs"
    runs_dir.mkdir(exist_ok=True)

    batches_per_epoch = math.ceil(args.train_size / args.batch_size)
    total_batches = args.epochs * batches_per_epoch

    config = {
        "train_file": str(args.train_file.resolve()),
        "expansion_batches": args.expansion_batches,
        "wm_update_weights": args.wm_update_weights,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "train_size": args.train_size,
        "batch_size": args.batch_size,
        "batches_per_epoch": batches_per_epoch,
        "total_training_batches": total_batches,
        "score": args.score,
        "forwarded_args": forwarded,
    }
    (args.output_dir / "grid_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    results_path = args.output_dir / "results.csv"
    previous_results = (
        read_previous_results(results_path) if args.resume else {}
    )
    rows: list[dict[str, object]] = []
    total_runs = (
        len(args.expansion_batches)
        * len(args.wm_update_weights)
        * len(args.seeds)
    )
    run_number = 0

    for duration in args.expansion_batches:
        for weight in args.wm_update_weights:
            for seed in args.seeds:
                run_number += 1
                name = (
                    f"expand_{safe(duration)}"
                    f"__wm_{safe(weight)}"
                    f"__seed_{seed}"
                )
                run_dir = runs_dir / name
                history = run_dir / "history.csv"
                completed_marker = run_dir / ".completed"
                result_key = (duration, float(weight), seed)

                command = [
                    sys.executable,
                    str(args.train_file),
                    "--schedule", "batch",
                    "--scheduled-sampling", "cumulative",
                    "--expansion-batches", str(duration),
                    "--optimizer-mode", "learned",
                    "--wm-update-weight", str(weight),
                    "--epochs", str(args.epochs),
                    "--train-size", str(args.train_size),
                    "--batch-size", str(args.batch_size),
                    "--seed", str(seed),
                    "--output-dir", str(run_dir),
                    *forwarded,
                ]
                row: dict[str, object] = {
                    "expansion_batches": duration,
                    "wm_update_weight": weight,
                    "seed": seed,
                    "normal_val_mse": "",
                    "des_val_mse": "",
                    "status": "",
                    "return_code": "",
                    "run_dir": str(run_dir),
                }

                if args.dry_run:
                    action = "SKIP" if (
                        args.resume
                        and (
                            completed_marker.exists()
                            or (
                                previous_results.get(result_key, {}).get("status")
                                == "ok"
                            )
                            or history_is_complete(history, args.epochs)
                        )
                    ) else "RUN"
                    print(
                        f"[{run_number}/{total_runs}] {action} {' '.join(command)}",
                        flush=True,
                    )
                    row["status"] = "dry_run"
                    rows.append(row)
                    continue

                previous_row = previous_results.get(result_key)
                appears_complete = args.resume and history.exists() and (
                    completed_marker.exists()
                    or (previous_row is not None and previous_row.get("status") == "ok")
                    or history_is_complete(history, args.epochs)
                )

                resumed = False
                if appears_complete:
                    try:
                        normal, des = read_score(history, args.score)
                    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
                        print(
                            f"[{run_number}/{total_runs}] Existing run {name} could "
                            f"not be read ({error}); rerunning it.",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        completed_marker.touch(exist_ok=True)
                        row.update(
                            normal_val_mse=normal,
                            des_val_mse=des,
                            status="ok",
                            return_code=0,
                        )
                        resumed = True
                        print(
                            f"[{run_number}/{total_runs}] SKIP completed run {name}",
                            flush=True,
                        )

                if not resumed:
                    # A directory without a trustworthy completion record belongs
                    # to a crashed/partial run. Start only this configuration over,
                    # while keeping every earlier completed configuration intact.
                    if run_dir.exists():
                        shutil.rmtree(run_dir)
                    print(
                        f"[{run_number}/{total_runs}] RUN {' '.join(command)}",
                        flush=True,
                    )
                    completed = subprocess.run(command, check=False)
                    row["return_code"] = completed.returncode
                    if completed.returncode == 0 and history.exists():
                        try:
                            normal, des = read_score(history, args.score)
                        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                            row["status"] = "failed"
                        else:
                            row.update(
                                normal_val_mse=normal,
                                des_val_mse=des,
                                status="ok",
                            )
                            completed_marker.touch(exist_ok=True)
                    else:
                        row["status"] = "failed"

                rows.append(row)
                write_csv(results_path, rows)

                if row["status"] == "failed" and not args.continue_on_error:
                    raise RuntimeError(f"Training failed for {name}")

    write_csv(results_path, rows)
    if args.dry_run:
        return

    normal_mean, normal_std, normal_n = aggregate(
        rows, args.expansion_batches, args.wm_update_weights, "normal_val_mse"
    )
    des_mean, des_std, des_n = aggregate(
        rows, args.expansion_batches, args.wm_update_weights, "des_val_mse"
    )

    save_heatmap(
        normal_mean,
        normal_std,
        normal_n,
        args.expansion_batches,
        args.wm_update_weights,
        f"Normal training: {args.score} validation MSE",
        args.output_dir / "normal_validation_heatmap.png",
    )
    save_heatmap(
        des_mean,
        des_std,
        des_n,
        args.expansion_batches,
        args.wm_update_weights,
        f"Cumulative DES: {args.score} validation MSE",
        args.output_dir / "des_validation_heatmap.png",
    )


if __name__ == "__main__":
    main()
