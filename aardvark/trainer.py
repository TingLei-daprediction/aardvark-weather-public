import os
import sys
import subprocess
import json
from background_normalization import check_checkpoint_normalization, compare_manifests
from increment_data import atomic_json, check_target_checkpoint
from physical_metrics import physical_metric_sums, finalize_physical_metrics
from pressure_height import check_pressure_height_checkpoint, pressure_height_metadata
from temperature_observations import CHECKPOINT_KEY, check_temperature_checkpoint

import numpy as np
import torch
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from misc_downscaling_functionality import *
from models import *
from loss_functions import *

sys.path.append("..")


class DDPTrainer:
    """
    Main class for training models using DDP
    """

    def __init__(
        self,
        model,
        rank,
        train_loader,
        val_loader,
        loss_function,
        save_path,
        learning_rate,
        sampler,
        weight_decay,
        test_loader=None,
        weights_path=None,
        resume_training=False,
        tune_film=False,
        background_norm_manifest=None,
        inference_only=False,
    ):
        self.rank = rank
        self.model = model
        self.sampler = sampler
        self.tune_film = tune_film
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_path = save_path
        self.loss_function = loss_function
        self.best_loss = 1000
        self.test_loader = test_loader
        self.resume_training = resume_training
        self.pressure_height = getattr(
            model, "pressure_height", pressure_height_metadata("off")
        )
        for dataset in (train_loader.dataset, val_loader.dataset):
            check_pressure_height_checkpoint(
                {
                    "pressure_height": getattr(
                        dataset, "pressure_height", pressure_height_metadata("off")
                    )
                },
                self.pressure_height,
            )
        if inference_only and (
            resume_training or not os.path.isfile(weights_path or "")
        ):
            raise ValueError(
                "inference_only requires a checkpoint file and no resume_training"
            )

        self.background_normalization = getattr(
            train_loader.dataset, "background_normalization", None
        )
        self.background_norm_manifest = background_norm_manifest
        self.target_normalization = getattr(
            train_loader.dataset, "target_normalization", None
        )
        check_target_checkpoint(
            (
                {"target_normalization": self.target_normalization}
                if self.target_normalization
                else {}
            ),
            getattr(val_loader.dataset, "target_normalization", None),
        )
        val_normalization = getattr(
            val_loader.dataset, "background_normalization", None
        )
        if self.background_normalization is not None:
            if val_normalization is None:
                raise ValueError(
                    "validation dataset is missing background normalization metadata"
                )
            compare_manifests(self.background_normalization, val_normalization)
        self.temperature_observation_input = getattr(
            train_loader.dataset, CHECKPOINT_KEY, None
        )
        check_temperature_checkpoint(
            {CHECKPOINT_KEY: self.temperature_observation_input},
            getattr(val_loader.dataset, CHECKPOINT_KEY, None),
        )
        checkpoint = self._load_weights_if_provided(weights_path)
        if self.rank == 0:
            temperature_path = os.path.join(save_path, f"{CHECKPOINT_KEY}.json")
            if os.path.isfile(temperature_path):
                with open(temperature_path, encoding="utf-8") as stream:
                    check_temperature_checkpoint(
                        {CHECKPOINT_KEY: json.load(stream)},
                        self.temperature_observation_input,
                    )
            if self.temperature_observation_input is not None:
                atomic_json(temperature_path, self.temperature_observation_input)
        if self.rank == 0 and self.target_normalization is not None:
            target_path = os.path.join(save_path, "target_normalization.json")
            if os.path.isfile(target_path):
                with open(target_path, encoding="utf-8") as stream:
                    check_target_checkpoint(
                        {"target_normalization": json.load(stream)},
                        self.target_normalization,
                    )
            atomic_json(target_path, self.target_normalization)
        if self.rank == 0 and self.background_normalization is not None:
            manifest_path = os.path.join(save_path, "background_normalization.json")
            if os.path.exists(manifest_path):
                with open(manifest_path, encoding="utf-8") as stream:
                    compare_manifests(json.load(stream), self.background_normalization)
            with open(manifest_path, "w", encoding="utf-8") as stream:
                json.dump(self.background_normalization, stream, indent=2)
        if self.resume_training and checkpoint is None:
            raise ValueError("resume_training requires a readable checkpoint file")
        self.model = self.model.to(rank)
        self.model = DDP(self.model, device_ids=[rank], find_unused_parameters=True)

        if inference_only:
            return

        if self.model.module.decoder == "vit":
            self.opt = torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                betas=(0.9, 0.95),
                weight_decay=1e-5,
            )
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.opt, 891 * 80)
        else:
            self.opt = torch.optim.Adam(
                model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )
        self.losses = []
        self.train_losses = []
        self.maes = []
        self.start_epoch = 0
        if self.resume_training:
            self._restore_training_state(checkpoint)

    def _load_weights_if_provided(self, weights_path):
        if not weights_path:
            return None
        if not os.path.exists(weights_path):
            if (
                self.target_normalization
                and self.target_normalization["target_mode"] == "increment"
            ):
                raise FileNotFoundError(weights_path)
            if (
                self.background_normalization is not None
                and self.background_normalization["background_input"] == "raw"
            ):
                raise FileNotFoundError(weights_path)
            print(f"Warning: weights path not found, skipping load: {weights_path}")
            return None
        if os.path.isdir(weights_path):
            if (
                self.target_normalization
                and self.target_normalization["target_mode"] == "increment"
            ):
                raise ValueError("increment weights_dir must be a checkpoint file")
            if (
                self.background_normalization is not None
                and self.background_normalization["background_input"] == "raw"
            ):
                raise ValueError(
                    "weights_dir must name a checkpoint file, not a directory"
                )
            print(
                f"Warning: weights path is a directory, skipping load: {weights_path}"
            )
            return None
        checkpoint = torch.load(weights_path, map_location="cpu")
        check_temperature_checkpoint(checkpoint, getattr(self, CHECKPOINT_KEY, None))
        check_pressure_height_checkpoint(
            checkpoint,
            getattr(self, "pressure_height", pressure_height_metadata("off")),
        )
        check_checkpoint_normalization(
            checkpoint,
            self.background_normalization,
            weights_path,
            self.background_norm_manifest,
            target_normalization=self.target_normalization,
        )
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint
        if isinstance(state_dict, dict) and state_dict:
            keys = list(state_dict.keys())
            if keys and keys[0].startswith("module."):
                state_dict = {
                    k.replace("module.", "", 1): v for k, v in state_dict.items()
                }
        # strict=True: a partially-matching checkpoint (missing keys) must fail loudly
        # rather than silently run with randomly-initialized weights -- essential for
        # eval-only/inference runs (--epoch 0), where wrong output would look plausible.

        self.model.load_state_dict(state_dict, strict=True)
        return checkpoint

    def _restore_training_state(self, checkpoint):
        required = ("epoch", "optimizer_state_dict")
        missing = [key for key in required if key not in checkpoint]
        if missing:
            raise ValueError(f"resume checkpoint missing training state: {missing}")
        self.opt.load_state_dict(checkpoint["optimizer_state_dict"])
        device = torch.device("cuda", self.rank)
        for state in self.opt.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        if hasattr(self, "scheduler"):
            if "scheduler_state_dict" not in checkpoint:
                raise ValueError("resume checkpoint missing scheduler_state_dict")
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_loss = float(
            checkpoint.get("best_loss", checkpoint.get("loss", 1000))
        )
        for attribute, filename in (
            ("losses", f"losses_{self.rank}.npy"),
            ("train_losses", f"train_losses_{self.rank}.npy"),
        ):
            path = os.path.join(self.save_path, filename)
            if os.path.isfile(path):
                # checkpoint_last is authoritative. A job can die after writing a history
                # entry but before atomically replacing checkpoint_last; discard that orphan
                # entry so history index N continues to correspond to epoch_N.

                setattr(
                    self,
                    attribute,
                    np.load(path).tolist()[: self.start_epoch],
                )
        print(
            f"[INFO] rank {self.rank} resuming at epoch {self.start_epoch} "
            f"with best_loss={self.best_loss:.6g}",
            flush=True,
        )

    def _checkpoint_state(self, epoch, loss):
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
            "loss": loss,
            "best_loss": self.best_loss,
            "pressure_height": getattr(
                self, "pressure_height", pressure_height_metadata("off")
            ),
        }
        if self.background_normalization is not None:
            state["background_normalization"] = self.background_normalization
        if self.target_normalization is not None:
            state["target_normalization"] = self.target_normalization
        temperature_input = getattr(self, CHECKPOINT_KEY, None)
        if temperature_input is not None:
            state[CHECKPOINT_KEY] = temperature_input
        if hasattr(self, "scheduler"):
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        return state

    def _save_last_checkpoint(self, epoch, loss):
        path = os.path.join(self.save_path, "checkpoint_last")
        temporary = path + ".tmp"
        torch.save(self._checkpoint_state(epoch, loss), temporary)
        os.replace(temporary, path)

    def _unravel_to_numpy(self, x):
        return x.view(-1).detach().cpu().numpy()

    def eval_epoch(self, fix_sigma, epoch):

        self.model.eval()

        mae = []
        lf = []
        lf_unnorm = []
        dataset = self.val_loader.dataset
        physical_rtma = getattr(dataset, "monthly", False) and not getattr(
            dataset, "diff", False
        )
        if physical_rtma and not getattr(dataset, "include_physical_targets", False):
            raise ValueError(
                "monthly RTMA physical validation requires include_physical_targets=True "
                "on the validation dataset"
            )
        physical_sums = None

        with torch.no_grad():
            for count, task in enumerate(self.val_loader):

                out = self.model(task, film_index=0)

                prev_step = None

                mae.append(
                    np.nanmean(
                        np.abs(
                            task["y_target"].detach().cpu()
                            - out[..., : task["y_target"].shape[-1]].detach().cpu()
                        )
                    )
                )
                l = (
                    self.loss_function(
                        task["y_target"], out, prev_step, fix_sigma=fix_sigma
                    )
                    .detach()
                    .item()
                )
                lf.append(l)

                if physical_rtma:
                    physical_prediction = dataset.physical_analysis(out, task)
                    physical_truth = task["physical_analysis_current"]
                    physical_background = dataset.physical_background(task)
                    to_numpy = lambda value: value.detach().cpu().numpy()
                    sums = physical_metric_sums(
                        to_numpy(physical_prediction),
                        to_numpy(physical_truth),
                        to_numpy(physical_background),
                    )
                    physical_sums = (
                        sums if physical_sums is None else physical_sums + sums
                    )
                    continue

                try:
                    if hasattr(self.train_loader.dataset, "unnorm_base_context"):
                        ic = self.train_loader.dataset.unnorm_base_context(
                            task["y_context"][:, :-11, ...]
                        ).permute(0, 3, 2, 1)
                    else:
                        ic = None
                    unnorm_pred = self.train_loader.dataset.unnorm_pred(out)
                    unnorm_target = self.train_loader.dataset.unnorm_pred(
                        task["y_target"]
                    )

                    if ic is not None:
                        unnorm_pred = unnorm_pred + ic
                        unnorm_target = unnorm_target + ic
                    lu = (
                        self.loss_function(
                            unnorm_target,
                            unnorm_pred,
                            prev_step,
                            fix_sigma=fix_sigma,
                            expand=True,
                        )
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    lf_unnorm.append(lu)
                except Exception as exc:
                    if not getattr(self, "_warned_unnorm", False):
                        debug_info = {
                            "era5_mode": getattr(
                                self.train_loader.dataset, "era5_mode", None
                            ),
                            "y_target": (
                                tuple(task["y_target"].shape)
                                if "y_target" in task
                                else None
                            ),
                            "y_context": (
                                tuple(task["y_context"].shape)
                                if "y_context" in task
                                else None
                            ),
                            "out": tuple(out.shape) if "out" in locals() else None,
                            "ic": tuple(ic.shape) if "ic" in locals() else None,
                            "means": getattr(
                                getattr(self.train_loader.dataset, "means", None),
                                "shape",
                                None,
                            ),
                            "stds": getattr(
                                getattr(self.train_loader.dataset, "stds", None),
                                "shape",
                                None,
                            ),
                        }
                        print(
                            f"[WARN] unnorm_pred failed in eval_epoch: {exc} "
                            f"debug={debug_info}",
                            flush=True,
                        )
                        self._warned_unnorm = True
                    pass
            if self.test_loader is not None:
                forecasts = []
                targets = []
                stations = []

                for count, task in enumerate(self.test_loader):
                    out = self.model(task, film_index=0)
                    forecasts.append(unnormalise_hadisd_tas(out.detach().cpu().numpy()))
                    targets.append(
                        unnormalise_hadisd_tas(task["y_target"].detach().cpu().numpy())
                    )
                    stations.append(
                        task["downscaling"]["x_target"].detach().cpu().numpy() * 360
                    )
                # Save the test outputs

                np.save(
                    self.save_path + f"forecast_{self.rank}_{self.epoch}.npy",
                    np.concatenate(forecasts, axis=0),
                )
                np.save(
                    self.save_path + f"targets_{self.rank}_{self.epoch}.npy",
                    np.concatenate(targets, axis=0),
                )
                np.save(
                    self.save_path + f"stations_{self.rank}_{self.epoch}.npy",
                    np.concatenate(stations, axis=0),
                )
        log_loss = np.nanmean(np.array(lf))

        if physical_rtma:
            if physical_sums is None:
                raise ValueError("empty monthly RTMA validation set")
            # NCCL requires CUDA tensors; Gloo can aggregate on CPU.
            metric_device = (
                out.device
                if torch.distributed.get_backend() == "nccl"
                else torch.device("cpu")
            )
            distributed_sums = torch.as_tensor(
                physical_sums, dtype=torch.float64, device=metric_device
            )
            torch.distributed.all_reduce(
                distributed_sums, op=torch.distributed.ReduceOp.SUM
            )
            metrics = finalize_physical_metrics(distributed_sums.cpu().numpy())
            metrics.update(
                epoch=epoch,
                target_mode=dataset.target_mode,
                spatial_weighting="uniform",
                channel_order=self.background_normalization["channel_order"][
                    dataset.var_start : dataset.var_end
                ],
            )
            if self.rank == 0:
                atomic_json(
                    os.path.join(self.save_path, "physical_analysis_metrics.json"),
                    metrics,
                )
                atomic_json(
                    os.path.join(
                        self.save_path, f"physical_analysis_metrics_epoch_{epoch}.json"
                    ),
                    metrics,
                )
                print("[physical analysis RMSE] " + json.dumps(metrics), flush=True)
            log_loss_unnorm = np.asarray(metrics["rmse"])
            if log_loss < self.best_loss or self.epoch == 0:
                if dataset.target_mode == "increment":
                    outputs = {
                        "unnorm_increment_preds": dataset.unnorm_pred(
                            out[..., : dataset.var_end - dataset.var_start]
                        ),
                        "unnorm_increment_targets": dataset.unnorm_pred(
                            task["y_target"]
                        ),
                        "unnorm_analysis_preds": physical_prediction,
                        "unnorm_analysis_targets": physical_truth,
                    }
                else:
                    outputs = {
                        "unnorm_preds": physical_prediction,
                        "unnorm_targets": physical_truth,
                    }
                for name, value in outputs.items():
                    np.save(
                        os.path.join(self.save_path, f"{name}_{self.rank}.npy"),
                        value.detach().cpu().numpy(),
                    )
            if self.rank == 0 and self.epoch % 5 == 0:
                prefix = (
                    "normalized_increment_"
                    if dataset.target_mode == "increment"
                    else ""
                )
                np.save(
                    os.path.join(self.save_path, prefix + "preds_eval.npy"),
                    out.detach().cpu().numpy(),
                )
                np.save(
                    os.path.join(self.save_path, prefix + "y_target_eval.npy"),
                    task["y_target"].detach().cpu().numpy(),
                )
            return log_loss, log_loss_unnorm

        if log_loss < self.best_loss:
            np.save(
                self.save_path + f"unnorm_preds_{self.rank}.npy",
                self.train_loader.dataset.unnorm_pred(out).detach().cpu().numpy(),
            )
            np.save(
                self.save_path + f"unnorm_targets_{self.rank}.npy",
                self.train_loader.dataset.unnorm_pred(task["y_target"])
                .detach()
                .cpu()
                .numpy(),
            )
        if lf_unnorm:
            log_loss_unnorm = np.nanmean(np.stack(lf_unnorm), axis=0)
        else:
            log_loss_unnorm = np.nan
        if np.logical_and(self.rank == 0, self.epoch % 5 == 0):

            np.save(self.save_path + "preds_eval.npy", out.cpu().numpy())
            np.save(
                self.save_path + "y_target_eval.npy", task["y_target"].cpu().numpy()
            )
        return log_loss, log_loss_unnorm

    def train(self, n_epochs=100):

        torch.cuda.set_device(self.rank)
        subprocess.run(["cp", "reproduce_training.sh", f"{self.save_path}"])

        train_loss = []
        rmse_path = os.path.join(self.save_path, f"rmse_{self.rank}.npy")
        ll = (
            np.load(rmse_path).tolist()[: self.start_epoch]
            if self.resume_training and os.path.isfile(rmse_path)
            else []
        )

        fix_sigma = False
        prev_step = None

        if self.start_epoch == 0:
            self.epoch = 0
            epoch_loss, log_loss_unnorm = self.eval_epoch(fix_sigma, 0)
            train_loss = np.mean(train_loss)
        for epoch in range(self.start_epoch, n_epochs):
            self.epoch = epoch

            self.sampler.set_epoch(epoch)

            self.model.train()
            train_loss = []
            use_tqdm = self.rank == 0 and sys.stdout.isatty()
            with tqdm(self.train_loader, unit="batch", disable=not use_tqdm) as tepoch:
                tepoch.set_description(f"epoch {epoch + 1}/{n_epochs}")
                for count, task in enumerate(tepoch):
                    out = self.model(task, film_index=0)

                    if not getattr(self, "_warned_nan_train", False):
                        tgt = task["y_target"]
                        out_nan = torch.isnan(out).any().item()
                        tgt_nan = torch.isnan(tgt).any().item()
                        out_inf = torch.isinf(out).any().item()
                        tgt_inf = torch.isinf(tgt).any().item()
                        if out_nan or tgt_nan or out_inf or tgt_inf:

                            def _safe_min_max(tensor):
                                if hasattr(torch, "nanmin"):
                                    return (
                                        torch.nanmin(tensor).item(),
                                        torch.nanmax(tensor).item(),
                                    )
                                inf = torch.tensor(float("inf"), device=tensor.device)
                                neg_inf = torch.tensor(
                                    float("-inf"), device=tensor.device
                                )
                                t_min = torch.min(
                                    torch.where(torch.isnan(tensor), inf, tensor)
                                )
                                t_max = torch.max(
                                    torch.where(torch.isnan(tensor), neg_inf, tensor)
                                )
                                return t_min.item(), t_max.item()

                            out_min, out_max = _safe_min_max(out)
                            tgt_min, tgt_max = _safe_min_max(tgt)
                            print(
                                "[WARN] NaN/Inf detected in train batch "
                                f"{count}: out_nan={out_nan} out_inf={out_inf} "
                                f"tgt_nan={tgt_nan} tgt_inf={tgt_inf} "
                                f"out_min={out_min} out_max={out_max} "
                                f"tgt_min={tgt_min} tgt_max={tgt_max} "
                                f"out_shape={tuple(out.shape)} "
                                f"tgt_shape={tuple(tgt.shape)}",
                                flush=True,
                            )
                            self._warned_nan_train = True
                    loss = self.loss_function(
                        task["y_target"], out, prev_step, fix_sigma=fix_sigma
                    )

                    loss.backward()
                    tepoch.set_postfix(loss=loss.item())
                    prev_step = out

                    self.opt.step()
                    self.opt.zero_grad()
                    train_loss.append(loss.item())
                    try:
                        if self.model.module.decoder == "vit":
                            if epoch > 20:
                                self.scheduler.step()
                    except:
                        pass
            epoch_loss, log_loss_unnorm = self.eval_epoch(fix_sigma, epoch)
            train_loss = np.mean(train_loss)
            if self.rank == 0:
                print(
                    f"[INFO] epoch {epoch + 1}/{n_epochs} "
                    f"train_loss={train_loss:.6f} val_loss={epoch_loss:.6f}",
                    flush=True,
                )
            ll.append(log_loss_unnorm)

            self.losses.append(epoch_loss)
            self.train_losses.append(train_loss)
            np.save(
                self.save_path + "losses_{}.npy".format(self.rank),
                np.array(self.losses),
            )
            np.save(
                self.save_path + "train_losses_{}.npy".format(self.rank),
                np.array(self.train_losses),
            )
            np.save(self.save_path + "rmse_{}.npy".format(self.rank), np.array(ll))

            if epoch_loss < self.best_loss:
                self.best_loss = epoch_loss

                if self.rank == 0:
                    torch.save(
                        self._checkpoint_state(epoch, epoch_loss),
                        self.save_path + "epoch_{}".format(epoch),
                    )
                try:
                    np.save(
                        self.save_path + "preds_train.npy".format(epoch),
                        out.detach().cpu().numpy(),
                    )
                    np.save(
                        self.save_path + "y_target_train.npy".format(epoch),
                        task["y_target"].detach().cpu().numpy(),
                    )
                except:
                    pass
            if self.rank == 0:
                self._save_last_checkpoint(epoch, epoch_loss)


class DDPTrainerE2E:
    """
    Training class for E2E
    """

    def __init__(
        self,
        model,
        rank,
        train_loader,
        val_loader,
        loss_function,
        save_path,
        learning_rate,
        sampler,
        weight_decay,
        hadisd_variable_name,
        test_loader=None,
        weights_path=None,
        tune_film=False,
    ):

        self.rank = rank
        self.model = model
        self.sampler = sampler
        self.tune_film = tune_film
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_path = save_path
        self.loss_function = loss_function
        self.best_loss = 1000
        self.test_loader = test_loader
        self.hadisd_variable_name = hadisd_variable_name

        self._load_weights_if_provided(weights_path)

        self.model = self.model.to(rank)
        self.model = DDP(self.model, device_ids=[rank], find_unused_parameters=True)

        if self.model.module.decoder == "vit":
            self.opt = torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                betas=(0.9, 0.95),
                weight_decay=1e-5,
            )
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.opt, 891 * 80)
        else:
            self.opt = torch.optim.Adam(
                model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )
        self.losses = []
        self.train_losses = []

        self.maes = []

    def _load_weights_if_provided(self, weights_path):
        if not weights_path:
            return
        if not os.path.exists(weights_path):
            print(f"Warning: weights path not found, skipping load: {weights_path}")
            return
        if os.path.isdir(weights_path):
            print(
                f"Warning: weights path is a directory, skipping load: {weights_path}"
            )
            return
        checkpoint = torch.load(weights_path, map_location="cpu")
        check_target_checkpoint(checkpoint, None)
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint
        if isinstance(state_dict, dict) and state_dict:
            keys = list(state_dict.keys())
            if keys and keys[0].startswith("module."):
                state_dict = {
                    k.replace("module.", "", 1): v for k, v in state_dict.items()
                }
        self.model.load_state_dict(state_dict, strict=False)

    def _unravel_to_numpy(self, x):
        return x.view(-1).detach().cpu().numpy()

    def eval_epoch(self, fix_sigma, epoch):

        self.model.eval()

        mae = []
        lf = []
        lf_unnorm = []

        with torch.no_grad():
            forecasts = []
            targets = []
            stations = []
            indices = []
            use_tqdm = self.rank == 0 and sys.stdout.isatty()
            for count, task in tqdm(enumerate(self.val_loader), disable=not use_tqdm):

                out = self.model(task, film_index=0)
                forecasts.append(
                    unnormalise_hadisd_var(
                        out.detach().cpu().numpy(), self.hadisd_variable_name
                    )
                )
                targets.append(
                    unnormalise_hadisd_var(
                        task["y_target"].detach().cpu().numpy(),
                        self.hadisd_variable_name,
                    )
                )
                stations.append(
                    task["downscaling"]["x_target"].detach().cpu().numpy() * 360
                )
                indices.append(task["index"])

                prev_step = None

                mae.append(
                    np.nanmean(
                        np.abs(
                            task["y_target"].detach().cpu()
                            - out[..., : task["y_target"].shape[-1]].detach().cpu()
                        )
                    )
                )
                l = (
                    self.loss_function(
                        task["y_target"], out, prev_step, fix_sigma=fix_sigma
                    )
                    .detach()
                    .item()
                )
                lf.append(l)

                try:
                    ic = self.train_loader.dataset.unnorm_base_context(
                        task["y_context"][:, :-11, ...]
                    ).permute(0, 3, 2, 1)
                    unnorm_pred = self.train_loader.dataset.unnorm_pred(out)
                    unnorm_target = self.train_loader.dataset.unnorm_pred(
                        task["y_target"]
                    )

                    unnorm_pred = unnorm_pred + ic
                    unnorm_target = unnorm_target + ic

                    lu = (
                        self.loss_function(
                            unnorm_target,
                            unnorm_pred,
                            prev_step,
                            fix_sigma=fix_sigma,
                            expand=True,
                        )
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    lf_unnorm.append(lu)
                except:
                    pass
            # Save the test outputs

            np.save(
                self.save_path + f"val_forecast_{self.rank}_{self.epoch}.npy",
                np.concatenate(forecasts, axis=0),
            )
            np.save(
                self.save_path + f"val_targets_{self.rank}_{self.epoch}.npy",
                np.concatenate(targets, axis=0),
            )
            np.save(
                self.save_path + f"val_stations_{self.rank}_{self.epoch}.npy",
                np.concatenate(stations, axis=0),
            )
            np.save(
                self.save_path + f"val_indices_{self.rank}_{self.epoch}.npy",
                np.concatenate(indices, axis=0),
            )

            if self.test_loader is not None:
                forecasts = []
                targets = []
                stations = []
                indices = []

                for count, task in enumerate(self.test_loader):
                    out = self.model(task, film_index=0)
                    forecasts.append(
                        unnormalise_hadisd_var(
                            out.detach().cpu().numpy(), self.hadisd_variable_name
                        )
                    )
                    targets.append(
                        unnormalise_hadisd_var(
                            task["y_target"].detach().cpu().numpy(),
                            self.hadisd_variable_name,
                        )
                    )
                    stations.append(
                        task["downscaling"]["x_target"].detach().cpu().numpy() * 360
                    )
                    indices.append(task["index"])
                np.save(
                    self.save_path + f"test_forecast_{self.rank}_{self.epoch}.npy",
                    np.concatenate(forecasts, axis=0),
                )
                np.save(
                    self.save_path + f"test_targets_{self.rank}_{self.epoch}.npy",
                    np.concatenate(targets, axis=0),
                )
                np.save(
                    self.save_path + f"test_stations_{self.rank}_{self.epoch}.npy",
                    np.concatenate(stations, axis=0),
                )
                np.save(
                    self.save_path + f"test_indices_{self.rank}_{self.epoch}.npy",
                    np.concatenate(indices, axis=0),
                )
        log_loss = np.nanmean(np.array(lf))

        if log_loss < self.best_loss:
            np.save(
                self.save_path + f"unnorm_preds_{self.rank}.npy",
                self.train_loader.dataset.unnorm_pred(out).detach().cpu().numpy(),
            )
            np.save(
                self.save_path + f"unnorm_targets_{self.rank}.npy",
                self.train_loader.dataset.unnorm_pred(task["y_target"])
                .detach()
                .cpu()
                .numpy(),
            )
        log_loss_unnorm = np.nanmean(np.stack(lf_unnorm), axis=0)

        if np.logical_and(self.rank == 0, self.epoch % 5 == 0):

            np.save(self.save_path + "preds_eval.npy", out.cpu().numpy())
            np.save(
                self.save_path + "y_target_eval.npy", task["y_target"].cpu().numpy()
            )
        return log_loss, log_loss_unnorm

    def train(self, n_epochs=100):

        torch.cuda.set_device(self.rank)
        subprocess.run(["cp", "reproduce_training.sh", f"{self.save_path}"])

        train_loss = []
        ll = []

        fix_sigma = False
        prev_step = None

        self.epoch = 0
        epoch_loss, log_loss_unnorm = self.eval_epoch(fix_sigma, 0)
        train_loss = np.mean(train_loss)

        for epoch in range(n_epochs):
            self.epoch = epoch
            self.sampler.set_epoch(epoch)

            epoch_loss, log_loss_unnorm = self.eval_epoch(fix_sigma, epoch)
            train_loss = np.mean(train_loss)
            ll.append(log_loss_unnorm)

            self.losses.append(epoch_loss)
            self.train_losses.append(train_loss)
            np.save(
                self.save_path + "losses_{}.npy".format(self.rank),
                np.array(self.losses),
            )
            np.save(
                self.save_path + "train_losses_{}.npy".format(self.rank),
                np.array(self.train_losses),
            )
            np.save(self.save_path + "rmse_{}.npy".format(self.rank), np.array(ll))

            if epoch_loss < self.best_loss:
                self.best_loss = epoch_loss

                if self.rank == 0:
                    if self.model.module.decoder == "vit":
                        torch.save(
                            {
                                "epoch": epoch,
                                "model_state_dict": self.model.state_dict(),
                                "optimizer_state_dict": self.opt.state_dict(),
                                "scheduler_state_dict": self.scheduler.state_dict(),
                                "loss": epoch_loss,
                            },
                            self.save_path + "epoch_{}".format(epoch),
                        )
                    else:
                        torch.save(
                            {
                                "epoch": epoch,
                                "model_state_dict": self.model.state_dict(),
                                "optimizer_state_dict": self.opt.state_dict(),
                                "loss": epoch_loss,
                            },
                            self.save_path + "epoch_{}".format(epoch),
                        )
                try:
                    np.save(
                        self.save_path + "preds_train.npy".format(epoch),
                        out.detach().cpu().numpy(),
                    )
                    np.save(
                        self.save_path + "y_target_train.npy".format(epoch),
                        task["y_target"].detach().cpu().numpy(),
                    )
                except:
                    pass
            self.model.train()
            train_loss = []
            use_tqdm = self.rank == 0 and sys.stdout.isatty()
            with tqdm(self.train_loader, unit="batch", disable=not use_tqdm) as tepoch:
                for count, task in tqdm(enumerate(tepoch), disable=not use_tqdm):
                    out = self.model(task, film_index=0)

                    loss = self.loss_function(
                        task["y_target"], out, prev_step, fix_sigma=fix_sigma
                    )

                    loss.backward()
                    tepoch.set_postfix(loss=loss.item())
                    prev_step = out

                    self.opt.step()
                    self.opt.zero_grad()
                    train_loss.append(loss.item())
                    if self.model.module.decoder == "vit":
                        if epoch > 20:
                            self.scheduler.step()
