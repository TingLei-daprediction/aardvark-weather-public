#!/usr/bin/env python3
"""Plot available losses and physical fields using just a training/inference log.

Usage: python scripts/plot_run_summary.py /path/to/train.12345.out
Defaults: all channels, sample 0, rank 0, ./outputs/<log-stem>/.
The log supplies output/grid paths; its referenced training script supplies
fallback literal paths. Scripts are never executed and pickles never loaded.
An .err input also checks its sibling .out. Saved validation fields can come
from a best checkpoint; this command does not run inference or load weights.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def last_match(text, patterns):
    matches = [
        m for pattern in patterns for m in re.finditer(pattern, text, re.M | re.I)
    ]
    return (
        max(matches, key=lambda m: m.start())[1].strip().strip("\"'")
        if matches
        else None
    )


def extract_run_dir(log_path):
    return last_match(
        log_path.read_text(errors="replace"),
        [
            r"^\s*(?:New )?Output dir(?:ectory)?\s*:\s*(.+?)\s*$",
            r"^.*?\boutput=(\S+)\s*$",
            r"--output_dir\s*(?:=\s*)?(\"[^\"]+\"|'[^']+'|[^\s]+)",
        ],
    )


def script_settings(path):
    """Resolve simple literal assignments without executing shell code."""
    settings = {}
    if path is None or not path.is_file():
        return settings
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r"^\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)$", line)
        if not match:
            continue
        key, value = match.groups()
        try:
            parts = shlex.split(value, comments=True)
        except ValueError:
            continue
        if len(parts) != 1:
            continue
        value = re.sub(
            r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)",
            lambda m: settings.get(m[1] or m[2], m[0]),
            parts[0],
        )
        if not any(token in value for token in ("$", "`", ";")):
            settings[key] = value
    return settings


def grid_available(path):
    return all((path / name).is_file() for name in ("urma_x_ok.npy", "urma_y_ok.npy"))


def grid_from_manifest(run_dir):
    """Inference logs may omit data paths; use their normalization provenance."""
    manifest = run_dir / "background_normalization.json"
    if not manifest.is_file():
        return None
    try:
        metadata = json.loads(manifest.read_text())
        root = Path(metadata["mean_path"]).parent.parent
    except (ValueError, KeyError, TypeError):
        return None
    return next(
        (
            p
            for p in (root / "model_data_dir/grid_lon_lat", root / "urma")
            if grid_available(p)
        ),
        None,
    )


def discover(log_path):
    logs = [log_path]
    if log_path.suffix == ".err" and log_path.with_suffix(".out").is_file():
        logs.insert(0, log_path.with_suffix(".out"))
    texts = {p: p.read_text(errors="replace") for p in logs}
    text = "\n".join(texts.values())
    script = last_match(text, [r"^\s*Training script:\s*(.+?)\s*$"])
    script = Path(script) if script else None
    settings = script_settings(script)
    run_dir = next((value for p in logs if (value := extract_run_dir(p))), None)
    run_dir = run_dir or settings.get("output_dir")
    model_data = last_match(
        text, [r"^\s*--model_data_path\s*=\s*(.+?)\s*$"]
    ) or settings.get("model_data_dir")
    data_root = last_match(text, [r"^\s*--data_path\s*=\s*(.+?)\s*$"]) or settings.get(
        "data_root"
    )
    grid_config = last_match(
        text, [r"^\s*grid config\s*=\s*(.+?)\s*$"]
    ) or settings.get("grid_config")
    candidates = [Path(model_data) / "grid_lon_lat"] if model_data else []
    if data_root:
        candidates += [
            Path(data_root) / "model_data_dir/grid_lon_lat",
            Path(data_root) / "urma",
        ]
    return {
        "texts": texts,
        "training_script": script,
        "grid_config": grid_config,
        "run_dir": Path(run_dir) if run_dir else None,
        "grid_dir": next((p for p in candidates if grid_available(p)), None),
    }


def find_pair(run_dir, rank):
    for pair in [
        (f"unnorm_analysis_preds_{rank}.npy", f"unnorm_analysis_targets_{rank}.npy"),
        (f"unnorm_preds_{rank}.npy", f"unnorm_targets_{rank}.npy"),
        ("unnorm_preds.npy", "unnorm_targets.npy"),
    ]:
        if all((run_dir / name).is_file() for name in pair):
            return pair
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_file", type=Path)
    parser.add_argument(
        "--run_dir", type=Path, help="Override discovered run directory"
    )
    parser.add_argument("--grid_dir", type=Path, help="Override coordinate directory")
    parser.add_argument("--out_dir", type=Path, help="Default: ./outputs/<log-stem>")
    parser.add_argument("--channels", help="Comma-separated indices; default: all")
    parser.add_argument("--rank", default="0")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--loss_out", default="epoch_losses.png")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if not args.log_file.is_file():
        parser.error(f"Log not found: {args.log_file}")
    info = discover(args.log_file.resolve())
    run_dir = args.run_dir or info["run_dir"]
    if run_dir is None or not run_dir.is_dir():
        parser.error("Cannot locate run directory; supply --run_dir /path/to/run")
    run_dir = run_dir.resolve()
    grid_dir = args.grid_dir or info["grid_dir"] or grid_from_manifest(run_dir)
    out_dir = (args.out_dir or Path.cwd() / "outputs" / args.log_file.stem).resolve()
    pair = find_pair(run_dir, args.rank)
    print(
        f"Run directory: {run_dir}\nGrid directory: {grid_dir}\nOutput directory: {out_dir}",
        flush=True,
    )
    print(f"Saved physical fields: {pair}")
    print("Fields are saved validation samples; no checkpoint is evaluated.")
    commands, skipped = [], []
    epoch_log = next(
        (
            p
            for p, text in info["texts"].items()
            if re.search(r"\[INFO\] epoch \d+/", text)
        ),
        None,
    )
    physical_log = next(
        (p for p, text in info["texts"].items() if "[physical analysis RMSE] " in text),
        None,
    )
    loss_cmd = [sys.executable, str(SCRIPT_DIR / "plot_epoch_losses.py")]
    if epoch_log:
        commands.append(
            loss_cmd
            + ["--err_file", str(epoch_log), "--out", str(out_dir / args.loss_out)]
        )
    elif list(run_dir.glob("train_losses_*.npy")) or list(run_dir.glob("losses_*.npy")):
        commands.append(
            loss_cmd
            + ["--run_dir", str(run_dir), "--out", str(out_dir / args.loss_out)]
        )
    else:
        skipped.append("No normalized epoch loss history found")
    if physical_log:
        # Physical-only inference logs need no normalized epoch summaries.
        commands.append(
            [
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; "
                "sys.path.insert(0, sys.argv[1]); "
                "from plot_epoch_losses import plot_physical_metrics; "
                "plot_physical_metrics(Path(sys.argv[2]), Path(sys.argv[3]))",
                str(SCRIPT_DIR),
                str(physical_log),
                str(out_dir / "physical_analysis_rmse.png"),
            ]
        )
    else:
        skipped.append("No physical RMSE history found in log")
    print("Training physical RMSE cannot be inferred from normalized train_loss.")
    if pair:
        import numpy as np

        pred = np.load(run_dir / pair[0], mmap_mode="r")
        target = np.load(run_dir / pair[1], mmap_mode="r")
        if pred.ndim != 4 or pred.shape != target.shape:
            parser.error(
                f"Expected matching [sample, lat, lon, channel] arrays: {pred.shape}, {target.shape}"
            )
        if not 0 <= args.sample_index < pred.shape[0]:
            parser.error(f"sample_index must be in [0, {pred.shape[0] - 1}]")
        try:
            channels = (
                [int(c) for c in args.channels.split(",")]
                if args.channels
                else list(range(pred.shape[-1]))
            )
        except ValueError:
            parser.error("--channels must be comma-separated integers")
        if not channels or any(c < 0 or c >= pred.shape[-1] for c in channels):
            parser.error("Channel index outside saved array")
        if grid_dir is None or not grid_available(grid_dir):
            parser.error(
                "Cannot locate field coordinates; supply --grid_dir /path/to/grid_lon_lat"
            )
        lons, lats = [np.load(grid_dir / f"urma_{axis}_ok.npy") for axis in ("x", "y")]
        if pred.shape[1:3] != (len(lats), len(lons)):
            parser.error(
                "Saved field shape does not match discovered latitude/longitude grid"
            )
        for channel in channels:
            commands.append(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "plot_encoder_field.py"),
                    "--run_dir",
                    str(run_dir),
                    "--grid_dir",
                    str(grid_dir),
                    "--pred_file",
                    pair[0],
                    "--target_file",
                    pair[1],
                    "--sample_index",
                    str(args.sample_index),
                    "--channel",
                    str(channel),
                    "--out",
                    str(
                        out_dir / f"sample_{args.sample_index}_analysis_ch{channel}.png"
                    ),
                ]
            )
    else:
        skipped.append("No saved physical prediction/truth pair found")
    for reason in skipped:
        print(f"[SKIP] {reason}")
    if args.dry_run:
        for cmd in commands:
            print(shlex.join(cmd))
        return 0
    if not commands:
        parser.error("No plottable data found")
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for cmd in commands:
        print("$ " + shlex.join(cmd), flush=True)
        if subprocess.run(cmd).returncode:
            failed.append(cmd)
    manifest = {
        "logs": [str(p) for p in info["texts"]],
        "run_dir": str(run_dir),
        "grid_dir": str(grid_dir) if grid_dir else None,
        "training_script": (
            str(info["training_script"]) if info["training_script"] else None
        ),
        "grid_config": info["grid_config"],
        "prediction_files": [str(run_dir / name) for name in pair] if pair else [],
        "sample_index": args.sample_index,
        "note": "Saved validation fields may be from a best checkpoint, not checkpoint_last.",
        "skipped": skipped,
        "failed_commands": failed,
        "commands": commands,
    }
    (out_dir / "plot_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Plots and plot_sources.json: {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
