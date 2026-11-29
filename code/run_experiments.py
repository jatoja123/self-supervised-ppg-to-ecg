"""Run a series of train.py experiments defined in a YAML file.

Each run is a separate `python code/train.py` process, so memory, seeds and the
W&B run are clean between runs and one failed run does not stop the series.

Series file (see configs/experiments/data_fraction.yaml):

    base_config: lite.yaml        # path or file name inside configs/
    group: data_fraction_lite     # W&B group; default = series file name
    fixed: {epochs_gan: 10}       # overrides shared by all runs (optional)
    grid:                         # Cartesian product -> one run per combination
      data_fraction: [0.1, 0.25, 0.5, 1.0]

Usage (from the repository root or anywhere else):

    python code/run_experiments.py configs/experiments/data_fraction.yaml --dry-run
    python code/run_experiments.py configs/experiments/data_fraction.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
TRAIN_PY = CODE_DIR / "train.py"
RUN_DIR_PATTERN = re.compile(r"^Experiment directory:\s*(.+?)\s*$")


def load_series(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        series = yaml.safe_load(f) or {}
    unknown = sorted(set(series) - {"base_config", "group", "fixed", "grid"})
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {unknown}")
    if not series.get("base_config"):
        raise ValueError(f"{path}: 'base_config' is required")
    fixed = series.get("fixed") or {}
    grid = series.get("grid") or {}
    if not isinstance(fixed, dict) or not isinstance(grid, dict):
        raise ValueError(f"{path}: 'fixed' and 'grid' must be mappings")
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{path}: grid.{key} must be a non-empty list")
    overlap = sorted(set(fixed) & set(grid))
    if overlap:
        raise ValueError(f"{path}: keys both in 'fixed' and 'grid': {overlap}")
    series["fixed"], series["grid"] = fixed, grid
    series["group"] = series.get("group") or path.stem
    return series


def expand_grid(grid: dict) -> list[dict]:
    """Cartesian product of grid values, in the order keys appear in the file."""
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def _abbreviations(keys) -> dict:
    """data_fraction -> df, num_unet_layers -> nul; full names on collision."""
    short = {k: "".join(part[0] for part in k.split("_") if part) for k in keys}
    if len(set(short.values())) != len(short):
        return {k: k for k in keys}
    return short


def run_tag(params: dict, abbreviations: dict) -> str:
    return "_".join(f"{abbreviations[k]}{v}" for k, v in params.items())


def build_command(base_config: str, overrides: dict, tag: str) -> list[str]:
    cmd = [sys.executable, str(TRAIN_PY), "--config", str(base_config)]
    for key, value in overrides.items():
        # JSON is valid YAML, so train.py parses it back to the same value.
        cmd += ["--set", f"{key}={json.dumps(value)}"]
    if tag:
        cmd += ["--run-tag", tag]
    return cmd


def validate_configs(base_config: str, runs: list[dict]) -> None:
    """Build every ModelConfig up front so a typo fails before hours of training."""
    sys.path.insert(0, str(CODE_DIR))
    from train import ModelConfig  # imported lazily: pulls in torch

    for run in runs:
        try:
            ModelConfig.read_file(base_config, overrides=run["overrides"])
        except (ValueError, TypeError, FileNotFoundError) as exc:
            raise SystemExit(f"Invalid configuration for run '{run['tag']}': {exc}") from exc


def execute(cmd: list[str]) -> tuple[int, str | None]:
    """Run one training process, streaming its output and catching the run dir."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    run_dir = None
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            match = RUN_DIR_PATTERN.match(line)
            if match:
                run_dir = match.group(1)
        return proc.wait(), run_dir
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        raise


def write_summary(path: Path, series_file: Path, series: dict, results: list[dict]) -> None:
    payload = {"series_file": str(series_file), "base_config": series["base_config"],
               "group": series["group"], "fixed": series["fixed"], "runs": results}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("series", type=Path, help="YAML file describing the series")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop after the first failed run")
    args = parser.parse_args(argv)

    series_file = args.series.resolve()
    series = load_series(series_file)
    # train.py resolves configs/ and results/ relative to the working directory.
    os.chdir(REPO_ROOT)

    abbreviations = _abbreviations(series["grid"])
    runs = []
    for params in expand_grid(series["grid"]):
        overrides = {**series["fixed"], **params, "wandb_group": series["group"]}
        tag = run_tag(params, abbreviations)
        runs.append({"tag": tag, "overrides": overrides,
                     "cmd": build_command(series["base_config"], overrides, tag)})

    print(f"Series '{series['group']}': {len(runs)} run(s) from {series_file.name}")
    validate_configs(series["base_config"], runs)

    if args.dry_run:
        for i, run in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] " + subprocess.list2cmdline(run["cmd"]))
        return 0

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_root = REPO_ROOT / "results"
    results_root.mkdir(exist_ok=True)
    summary_path = results_root / f"series_{series['group']}_{timestamp}.json"

    results = []
    interrupted = False
    for i, run in enumerate(runs, 1):
        print(f"\n{'=' * 70}\n[{i}/{len(runs)}] {run['tag']}\n{'=' * 70}", flush=True)
        start = time.monotonic()
        try:
            returncode, run_dir = execute(run["cmd"])
            status = "ok" if returncode == 0 else "failed"
        except KeyboardInterrupt:
            returncode, run_dir, status, interrupted = None, None, "interrupted", True
        results.append({"tag": run["tag"], "overrides": run["overrides"], "status": status,
                        "returncode": returncode, "run_dir": run_dir,
                        "seconds": round(time.monotonic() - start, 1)})
        # Written after every run so a crash still leaves a record.
        write_summary(summary_path, series_file, series, results)
        if interrupted or (status == "failed" and args.stop_on_error):
            break

    print(f"\n{'=' * 70}\nSeries '{series['group']}' summary")
    for result in results:
        print(f"  {result['status']:<11} {result['tag']:<30} {result['seconds']:>8.0f}s  "
              f"{result['run_dir'] or '-'}")
    skipped = len(runs) - len(results)
    if skipped:
        print(f"  skipped: {skipped} run(s)")
    print(f"Summary file: {summary_path}")
    return 0 if all(r["status"] == "ok" for r in results) and not skipped else 1


if __name__ == "__main__":
    sys.exit(main())
