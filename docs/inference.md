# Inference over all supplied samples

Add `--inference_only` to the encoder's `train_module.py` command. Supply the
inference data through the usual `--data_path`, `--aux_data_path`,
`--model_data_path`, `--assim_train_start_date`, and `--assim_train_end_date`
options. Dates are inclusive UTC timestamps. An optional
`--assim_train_months_file` selects months within that range. Every selected
timestamp is predicted; validation dates and validation stride are ignored.
Omit `--assim_val_months_file`.

This mode loads the checkpoint, calls `model.eval()`, disables gradients, and
never creates an optimizer or updates weights. `--epoch` is forced to zero.
It requires a checkpoint **file** and cannot resume training. Current support
covers monthly RTMA surface assimilation (`--obs_set rtma_surface`,
`--time_freq 1H` or `15min`, `--diff 0`), with analysis or increment targets.
The same observations, labels, normalization files, grid configuration, and
background settings required by the checkpoint must be available. Labels are
required to calculate losses. No statistics are fitted to the inference data.

For an existing single-timestamp command, add `--inference_only` and widen
`--assim_train_start_date` / `--assim_train_end_date`. `--batch_size 1` predicts
one sample at a time; larger values process batches while still recording
separate losses and files for each sample. Multiple GPUs receive disjoint
indices without padding or dropping samples, including uneven sample counts.

An example submission using the new companion script:

```bash
export CHECKPOINT=/absolute/path/to/epoch_733
export DATA_ROOT=/absolute/path/to/inference_data/
export INFER_START=2022-02-01T00:00
export INFER_END=2022-02-28T23:00
export OUTPUT_DIR=/absolute/path/to/new_inference_run
export OBS_NORM_MODE=monthly  # match the checkpoint's observation normalization
sbatch --export=ALL training/infer-all-rtma.sh
```

Adjust the Slurm account, partition, QoS, and time limit for your allocation.
For an hourly increment checkpoint also set `TARGET_MODE=increment` and
`BACKGROUND_MODE=hourly`. The script defaults to analysis targets, normalized
background input, a daily 00Z background, static observation normalization, one
GPU, and batch size one. Override `GRID_CONFIG` when needed. Other overrides
are documented by the variables in the script; `DRY_RUN=1 bash
training/infer-all-rtma.sh` checks the checkpoint/grid paths and prints the command.
Request enough GPUs if increasing `WORLD_SIZE`.

Outputs are written under `OUTPUT_DIR/inference/`. Use a new output directory
for each run; a nonempty run root is rejected before any config is written.

- `metrics.csv`: one row per sample, sorted by dataset index, with UTC timestamp,
  configured loss, prediction filename, and per-channel physical analysis RMSE.
- `summary.json`: sample count, arithmetic mean of per-sample loss, and physical
  analysis RMSE accumulated over all valid grid points across samples and GPUs.
  The loss uses normalized analysis or increment targets according to
  `target_mode`. Physical RMSE has separate units for each channel; the summary
  records channel order. Physical masks match validation metrics: both analysis
  and background must be finite. A channel with no valid points or a nonfinite
  prediction on valid points prevents a successful summary. Nonfinite sample
  loss is retained in CSV and counted; `mean_loss` is null if any loss is nonfinite.
- `samples/sample_INDEX_TIMESTAMP.npz`: one archive per sample, written as soon
  as it is processed. Contains `sample_index`, `timestamp`, `loss`, normalized
  `prediction` / `target`, physical `physical_prediction` / `physical_target`,
  reconstructed `analysis_prediction` / `analysis_target`, and `background`.
  Archives also include `target_mode`, `channel_order`, and `run_id`, so an
  individual copied sample retains its interpretation.
  Field arrays have shape `(1, nlat, nlon, nchannel)`. For increment checkpoints,
  `physical_prediction` is the increment and `analysis_prediction` is background
  plus that increment. Prediction values are never masked for storage.
- `metrics_rank_N.csv`: the per-GPU records retained for diagnosis. A failed run
  can leave partial archives/CSVs; `summary.json` and the merged `metrics.csv`
  identify a completed run.

```python
import numpy as np

with np.load("/path/to/run/inference/samples/sample_00000000_20220201T000000Z.npz") as sample:
    print(sample["timestamp"].item(), sample["loss"].item())
    analysis = sample["analysis_prediction"][0]
```

CPU validation: `python -m unittest discover -s tests -p 'test_inference.py' -v`.
These tests cover batched outputs, filtered timestamps across a month boundary,
analysis/increment reconstruction, missing truth, fixed weights, and uneven
two-process Gloo inference including an empty rank. They also exercise the real
monthly RTMA loader with tiny files. Full checkpoint inference requires the GPU
environment and external datasets.

## Ting.Lei: best checkpoint from the one-year increment-hourly experiment

The prepared launcher is
`training/infer-pool-12month-increment-hourly-epoch60.sh`. It uses Annette's
`12month-selected-increment-hourly-warmstart2-26145875/epoch_59`, the checkpoint
from completed epoch 60. It preserves its baseline 24-channel inputs, increment
targets, hourly normalized background, static observation normalization, Grid B
336 x 174, and RMSE loss. The new feature here is all-sample inference;
`pressure_height_mode` is `off` for this checkpoint.

The default pool is the same twelve selected months used for fitting: odd months
of 2022 and even months of 2023, or 8,760 hourly samples. Scores on this pool
describe fitted-sample performance, rather than independent validation.

```bash
DRY_RUN=1 bash training/infer-pool-12month-increment-hourly-epoch60.sh
CHECK_ONLY=1 bash training/infer-pool-12month-increment-hourly-epoch60.sh
sbatch training/infer-pool-12month-increment-hourly-epoch60.sh
```

`CHECK_ONLY` loads the checkpoint on CPU, checks its stored epoch and normalization
against the real dataset, compares model/loss/input settings with its training
config, opens the selected data and probes at least one sample per month. It
creates no output directory and performs no model forward pass. The actual job
requests one H100, 16 CPUs, 128 GiB host memory and a four-hour initial budget;
batch size is two. Runtime and host-memory sufficiency still need a measured GPU
run. `BATCH_SIZE` can be changed; this script requires `WORLD_SIZE=1`.

Outputs default to Ting.Lei's data tree:
`/scratch3/NCEPDEV/gpu-emc-ai/Ting.Lei/rtma_ok_gridded_2022_2023/outputs/inference-increment-hourly-epoch60-training-pool-JOBID/`.
Set `OUTPUT_DIR` to another new destination if desired. Every sample retains
both truth and prediction. The full pool represents roughly 74 GiB of float32
field payload before compression under a conservative eight-field estimate;
actual `.npz` storage depends on compression and output channel count.

Select another pool through the same training-data interface. For example, all
February 2022 validation hours, with month filtering disabled:

```bash
MONTHS_FILE="" INFER_START=2022-02-01T00:00 INFER_END=2022-02-28T23:00 \
  sbatch --export=ALL training/infer-pool-12month-increment-hourly-epoch60.sh
```

For a one-hour smoke job before the full pool:

```bash
MONTHS_FILE="" INFER_START=2023-03-16T00:00 INFER_END=2023-03-16T00:00 BATCH_SIZE=1 \
  sbatch --export=ALL --time=00:30:00 training/infer-pool-12month-increment-hourly-epoch60.sh
```

Alternatively, `MONTHS_FILE` can name any selected-month manifest. Dates are
inclusive exact UTC hours. `CHECKPOINT` can override the checkpoint; its sibling
`config.pkl` must be readable and compatible. Full inference also writes
`inference_run.json` (checkpoint checksum, arguments, pool identity, verified
normalization and code revision), `inference_source.zip` (actual model sources,
including uncommitted changes), and `inference_grid_config.yaml`. These are saved
even on child-process failure; check `completed` and `inference/summary.json`.
