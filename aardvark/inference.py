"""Stream every monthly RTMA inference sample to disk without fitting weights."""

import csv
import json
import os

import numpy as np
import torch

from increment_data import atomic_json
from physical_metrics import physical_metric_sums, finalize_physical_metrics


def run_inference(model, loader, loss_function, output_dir, rank=0, world_size=1):
    """Use disjoint, ordered loader indices; aggregate only after all local forwards.

    Call with an unwrapped model rather than DDP: ranks may have unequal batch
    counts, including no batches. Each archive keeps a batch dimension of one.
    """
    dataset = loader.dataset
    if not (dataset.monthly and not dataset.diff and dataset.include_physical_targets):
        raise ValueError(
            "inference requires monthly RTMA physical targets and diff=False"
        )
    if len(dataset) == 0:
        raise ValueError("empty inference dataset")
    model.eval()
    run_path = os.path.normpath(output_dir)
    run_id = os.path.basename(
        os.path.dirname(run_path)
        if os.path.basename(run_path) == "inference"
        else run_path
    )
    channels = dataset.var_end - dataset.var_start
    channel_order = dataset.background_normalization["channel_order"][
        dataset.var_start : dataset.var_end
    ]
    fields = ["sample_index", "timestamp", "loss", "prediction_file"] + [
        f"analysis_rmse_{name}" for name in channel_order
    ]
    sums = np.zeros((5, channels), dtype=np.float64)
    loss_sum = 0.0
    finite_losses = 0
    sample_count = 0
    indices = iter(loader.sampler)
    to_numpy = lambda value: value.detach().cpu().numpy()
    os.makedirs(os.path.join(output_dir, "samples"), exist_ok=True)
    csv_path = os.path.join(output_dir, f"metrics_rank_{rank}.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        with torch.no_grad():
            for batch in loader:
                output = model(batch, film_index=0)
                physical_prediction = dataset.unnorm_pred(output[..., :channels])
                physical_target = dataset.unnorm_pred(batch["y_target"])
                analysis_prediction = dataset.physical_analysis(output, batch)
                analysis_target = batch["physical_analysis_current"]
                background = dataset.physical_background(batch)
                arrays = {
                    "prediction": to_numpy(output),
                    "target": to_numpy(batch["y_target"]),
                    "physical_prediction": to_numpy(physical_prediction),
                    "physical_target": to_numpy(physical_target),
                    "analysis_prediction": to_numpy(analysis_prediction),
                    "analysis_target": to_numpy(analysis_target),
                    "background": to_numpy(background),
                }
                for offset in range(output.shape[0]):
                    sample_index = int(next(indices))
                    date = dataset.dates[dataset.index[sample_index]]
                    timestamp = date.strftime("%Y-%m-%dT%H:%M:%SZ")
                    # Evaluate the configured training loss separately for each
                    # sample, even when the model processes several at once.
                    sample_slice = slice(offset, offset + 1)
                    loss = loss_function(
                        batch["y_target"][sample_slice],
                        output[sample_slice],
                        None,
                        fix_sigma=False,
                    ).item()
                    metrics = physical_metric_sums(
                        arrays["analysis_prediction"][sample_slice],
                        arrays["analysis_target"][sample_slice],
                        arrays["background"][sample_slice],
                    )
                    sums += metrics
                    # Empty channels are retained with undefined sample RMSE;
                    # the global summary validates coverage and bad predictions.
                    rmse = np.sqrt(
                        np.divide(
                            metrics[0],
                            metrics[1],
                            out=np.full(channels, np.nan),
                            where=(metrics[1] > 0) & (metrics[4] == 0),
                        )
                    )
                    filename = f"samples/sample_{sample_index:08d}_" + date.strftime(
                        "%Y%m%dT%H%M%SZ.npz"
                    )
                    np.savez_compressed(
                        os.path.join(output_dir, filename),
                        sample_index=sample_index,
                        timestamp=timestamp,
                        loss=loss,
                        target_mode=dataset.target_mode,
                        channel_order=np.asarray(channel_order),
                        run_id=run_id,
                        **{name: value[sample_slice] for name, value in arrays.items()},
                    )
                    row = dict(
                        sample_index=sample_index,
                        timestamp=timestamp,
                        loss=loss,
                        prediction_file=filename,
                    )
                    row.update(zip(fields[4:], rmse.tolist()))
                    writer.writerow(row)
                    sample_count += 1
                    if np.isfinite(loss):
                        loss_sum += loss
                        finite_losses += 1
                stream.flush()
                print(
                    f"[inference rank {rank}] saved {sample_count}/{len(loader.sampler)} samples",
                    flush=True,
                )

    # One collective after all CSVs close; no per-batch collectives or padded
    # DistributedSampler entries. Empty ranks contribute zero to every sum.
    totals = np.concatenate((sums.ravel(), [loss_sum, finite_losses, sample_count]))
    if torch.distributed.is_initialized():
        device = (
            next(model.parameters()).device
            if torch.distributed.get_backend() == "nccl"
            else torch.device("cpu")
        )
        reduced = torch.as_tensor(totals, dtype=torch.float64, device=device)
        torch.distributed.all_reduce(reduced)
        totals = reduced.cpu().numpy()
    sums = totals[:-3].reshape(5, channels)
    loss_sum, finite_losses, sample_count = totals[-3:]
    if sample_count != len(dataset):
        raise ValueError(
            f"inference saved {sample_count} samples; expected {len(dataset)}"
        )
    summary = finalize_physical_metrics(sums)
    summary.update(
        sample_count=int(sample_count),
        mean_loss=(
            float(loss_sum / sample_count) if finite_losses == sample_count else None
        ),
        nonfinite_loss_count=int(sample_count - finite_losses),
        loss_aggregation="arithmetic mean of per-sample configured loss in normalized target space",
        target_mode=dataset.target_mode,
        run_id=run_id,
        channel_order=channel_order,
        spatial_weighting="uniform",
        array_axis_order=["sample", "lat", "lon", "channel"],
    )
    if rank == 0:
        rows = []
        for source_rank in range(world_size):
            with open(
                os.path.join(output_dir, f"metrics_rank_{source_rank}.csv"),
                newline="",
                encoding="utf-8",
            ) as stream:
                rows.extend(csv.DictReader(stream))
        rows.sort(key=lambda row: int(row["sample_index"]))
        if [int(row["sample_index"]) for row in rows] != list(range(len(dataset))):
            raise ValueError("inference indices are missing or duplicated")
        with open(
            os.path.join(output_dir, "metrics.csv"), "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        atomic_json(os.path.join(output_dir, "summary.json"), summary)
        print("[inference complete] " + json.dumps(summary), flush=True)
    return summary
