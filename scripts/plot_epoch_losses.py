#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def load_series(patterns, root):
    series = []
    for pat in patterns:
        for path in sorted(root.glob(pat)):
            arr = np.load(path)
            if arr.ndim == 0:
                arr = np.array([arr])
            series.append(arr)
    return series


def truncate_to_complete(series_list):
    if not series_list:
        return np.array([])
    min_len = min(len(s) for s in series_list)
    if min_len == 0:
        return np.array([])
    stacked = np.stack([s[:min_len] for s in series_list], axis=0)
    return stacked.mean(axis=0)


def plot(args, train_mean, val_mean, batch_series, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4.5))
    if args.err_file:
        if args.plot_batches and batch_series.size:
            plt.plot(batch_series, label="batch_loss", alpha=0.4)
        if train_mean.size:
            plt.plot(
                np.arange(1, len(train_mean) + 1),
                train_mean,
                label="train_loss",
                linewidth=2,
            )
    else:
        if train_mean.size:
            plt.plot(train_mean, label="train_loss")
    if val_mean.size:
        epochs = np.arange(len(val_mean)) + (1 if args.err_file else 0)
        plt.plot(epochs, val_mean, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Mean Loss per Epoch (complete epochs)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def plot_physical_metrics(log_path, out_path):
    """Plot physical validation RMSE; keep the last record for each epoch.

    The initial evaluation and first trained epoch both use epoch=0 in logs.
    Keeping the last record omits the initial evaluation and aligns the curves
    with the one-based '[INFO] epoch' summaries.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = {}
    marker = "[physical analysis RMSE] "
    for line in log_path.read_text(errors="ignore").splitlines():
        if marker in line:
            record = json.loads(line.split(marker, 1)[1])
            records[int(record["epoch"])] = record
    if not records:
        raise RuntimeError("No physical analysis RMSE records found in log.")
    epochs = sorted(records)
    channels = records[epochs[0]]["channel_order"]
    units = {"tas": "K", "sh": "kg/kg", "psl": "Pa", "u": "m/s", "v": "m/s"}
    fig, axes = plt.subplots(len(channels), 1, figsize=(10, 12), sharex=True)
    axes = np.atleast_1d(axes)
    for channel, ax in zip(channels, axes):
        values = [
            records[e]["rmse"][records[e]["channel_order"].index(channel)]
            for e in epochs
        ]
        ax.plot(np.array(epochs) + 1, values, marker="o" if len(epochs) == 1 else None)
        ax.set_ylabel(f"{channel} ({units.get(channel, 'physical units')})")
        ax.grid(alpha=0.3)
    if len(epochs) == 1:
        axes[-1].set_xticks([epochs[0] + 1], ["Evaluation"])
        fig.suptitle(
            "Physical analysis RMSE (single evaluation; uniform spatial weighting)"
        )
    else:
        axes[-1].set_xlabel("Epoch (1-based)")
        fig.suptitle("Validation physical analysis RMSE (uniform spatial weighting)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path} ({len(epochs)} epochs)")


def main():
    parser = argparse.ArgumentParser(
        description="Plot mean train/val loss per epoch (complete epochs only)."
    )
    parser.add_argument(
        "--run_dir",
        help="Output run directory containing losses_*.npy and train_losses_*.npy",
    )
    parser.add_argument(
        "--err_file",
        help="Slurm log to parse: '[INFO] epoch N/M train_loss=.. val_loss=..' summary "
        "lines (sbatch runs, preferred when present) or tqdm 'N/N .. loss=..' lines "
        "(interactive runs).",
    )
    parser.add_argument(
        "--plot_batches",
        action="store_true",
        help="When using --err_file, also plot per-batch loss points.",
    )
    parser.add_argument(
        "--physical_out",
        help="Also plot per-channel physical analysis RMSE from --err_file. "
        "Filename is relative to the log directory unless absolute.",
    )
    parser.add_argument(
        "--out",
        default="epoch_losses.png",
        help="Output plot filename",
    )
    args = parser.parse_args()

    if args.err_file:
        err_path = Path(args.err_file)
        if not err_path.exists():
            raise FileNotFoundError(err_path)
        if args.physical_out:
            plot_physical_metrics(err_path, err_path.parent / args.physical_out)
        import re

        raw = err_path.read_text(errors="ignore")
        # tqdm writes carriage returns; normalize so regex can see each update.
        raw = raw.replace("\r", "\n")

        # Format A (sbatch logs): rank-0 epoch summaries printed by trainer.py,
        # "[INFO] epoch 12/300 train_loss=0.601118 val_loss=0.596723".
        # Preferred when present: one exact point per epoch, includes val loss.
        info_pattern = re.compile(
            r"\[INFO\] epoch (\d+)/\d+ train_loss=([0-9.+-eE]+) val_loss=([0-9.+-eE]+)"
        )
        info_matches = info_pattern.findall(raw)
        if info_matches:
            train_mean = np.array([float(t) for _, t, _ in info_matches])
            val_mean = np.array([float(v) for _, _, v in info_matches])
            batch_series = np.array([])
            out_path = err_path.parent / args.out
            plot(args, train_mean, val_mean, batch_series, out_path)
            return

        # Format B (interactive runs): tqdm lines like "365/365 ... loss=0.67".
        # Use the "cur/total" fields to group batch losses into epochs and
        # compute an epoch-mean loss per full pass through the data.
        pattern = re.compile(r"\b(\d+)/(\d+).*?loss=([0-9.+-eE]+)")
        batch_losses = []
        epoch_means = []
        cur_epoch = []
        for match in pattern.finditer(raw):
            try:
                cur = int(match.group(1))
                total = int(match.group(2))
                loss_str = match.group(3).rstrip("]")
                loss = float(loss_str)
                batch_losses.append(loss)
                cur_epoch.append(loss)
                if cur == total:
                    # End of an epoch: average all batch losses in this epoch.
                    epoch_means.append(float(np.mean(cur_epoch)))
                    cur_epoch = []
            except ValueError:
                continue
        if not batch_losses:
            raise RuntimeError(
                "No loss values found in err file (neither '[INFO] epoch' summary "
                "lines nor tqdm 'N/N ... loss=' lines)."
            )
        train_mean = np.array(epoch_means)
        val_mean = np.array([])
        batch_series = np.array(batch_losses)
        plot(args, train_mean, val_mean, batch_series, err_path.parent / args.out)
        return

    if not args.run_dir:
        raise RuntimeError("Provide --run_dir or --err_file.")
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    train_series = load_series(["train_losses_*.npy"], run_dir)
    val_series = load_series(["losses_*.npy"], run_dir)

    train_mean = truncate_to_complete(train_series)
    val_mean = truncate_to_complete(val_series)

    if train_mean.size == 0 and val_mean.size == 0:
        raise RuntimeError("No loss arrays found in run_dir.")
    plot(args, train_mean, val_mean, np.array([]), run_dir / args.out)


if __name__ == "__main__":
    main()
