#!/bin/bash
# Predict every supplied RTMA timestamp using the training-data input options.
# See docs/inference.md. Dates are inclusive and in UTC. No weights are updated.
#SBATCH -A fv3-cam
#SBATCH -J av-infer-all
#SBATCH -p u1-h100
#SBATCH -q gpuwf
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH -t 02:00:00
#SBATCH -o av-infer-all.%j.out
#SBATCH -e av-infer-all.%j.err

set -euo pipefail
repo_root="${REPO_ROOT:-/scratch3/NCEPDEV/fv3-cam/Ting.Lei/dr-aardvark/aardvark-weather-public}"
checkpoint="${CHECKPOINT:?Set CHECKPOINT to the trained checkpoint file}"
data_root="${DATA_ROOT:?Set DATA_ROOT to the inference data directory}"
data_root="${data_root%/}/"
infer_start="${INFER_START:?Set INFER_START to the first UTC timestamp}"
infer_end="${INFER_END:?Set INFER_END to the last UTC timestamp}"
output_dir="${OUTPUT_DIR:?Set OUTPUT_DIR to a new inference run directory}"
grid_config="${GRID_CONFIG:-${repo_root}/aardvark/grid_config_ok_reduced_grid_B.yaml}"
for required in "$checkpoint" "$grid_config"; do
  [[ -f "$required" ]] || { echo "ERROR: missing file: $required" >&2; exit 1; }
done

cmd=(python "$repo_root/aardvark/train_module.py"
  --inference_only
  --output_dir "$output_dir"
  --weights_dir "$checkpoint"
  --world_size "${WORLD_SIZE:-1}"
  --master_port "${MASTER_PORT:-12373}"
  --decoder vit_assimilation
  --loss rmse
  --diff 0
  --obs_set rtma_surface
  --era5_mode rtma_ok_sfc
  --in_channels 24
  --int_channels 24
  --mode assimilation
  --batch_size "${BATCH_SIZE:-1}"
  --start_ind 0
  --end_ind 5
  --cmd_init_ls 2e-4
  --data_path "$data_root"
  --aux_data_path "${AUX_DATA_ROOT:-$data_root}"
  --model_data_path "${MODEL_DATA_DIR:-${data_root}model_data_dir}"
  --assim_train_start_date "$infer_start"
  --assim_train_end_date "$infer_end"
  --time_freq 1H
  --obs_norm_mode "${OBS_NORM_MODE:-static}"
  --background_mode "${BACKGROUND_MODE:-daily_00z}"
  --background_input "${BACKGROUND_INPUT:-normalized}"
  --target_mode "${TARGET_MODE:-analysis}"
  --grid_config "$grid_config")
if [[ -n "${MONTHS_FILE:-}" ]]; then
  cmd+=(--assim_train_months_file "$MONTHS_FILE")
fi
if [[ -n "${BACKGROUND_NORM_MANIFEST:-}" ]]; then
  cmd+=(--background_norm_manifest "$BACKGROUND_NORM_MANIFEST")
fi
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  exit 0
fi

source "${CONDA_ACTIVATE:-/scratch3/NCEPDEV/fv3-cam/Ting.Lei/dr-miniconda3/bin/activate}" aardvark-env
unset PYTHONPATH
cd "$repo_root/training"
mkdir -p "$output_dir"
"${cmd[@]}"
echo "Saved all predictions and metrics under $output_dir/inference"
