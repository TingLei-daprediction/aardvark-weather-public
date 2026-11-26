"""CPU checks for complete, ordered inference output and physical metrics."""

import csv
import contextlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aardvark"))
from inference import run_inference
from loss_functions import RmseLoss


class InferenceDataset(Dataset):
    monthly = True
    diff = False
    include_physical_targets = True
    var_start = 0
    var_end = 2
    background_normalization = {"channel_order": ["tas", "sh"]}

    def __init__(self, target_mode="analysis", count=5):
        self.target_mode = target_mode
        self.dates = pd.date_range("2022-01-31T22:00", periods=12, freq="1H")
        self.index = np.array([0, 2, 3, 5, 7])[:count]
        self.std = torch.tensor([2.0, 4.0])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        target = torch.full((2, 3, 2), float(index))
        target[0, 0, 0] = float("nan")
        background = torch.full_like(target, 100.0)
        truth = self.unnorm_pred(target)
        if self.target_mode == "increment":
            truth = truth + background
        return {
            "y_target": target,
            "physical_analysis_current": truth,
            "physical_background_current": background,
        }

    def unnorm_pred(self, value):
        return value * self.std + 10

    def physical_background(self, batch):
        return batch["physical_background_current"]

    def physical_analysis(self, output, batch):
        result = self.unnorm_pred(output)
        if self.target_mode == "increment":
            result = result + self.physical_background(batch)
        return result


class InferenceModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.5))
        self.dropout = torch.nn.Dropout(0.9)

    def forward(self, batch, film_index=0):
        if self.training or torch.is_grad_enabled():
            raise AssertionError("inference must disable training and autograd")
        return batch["y_target"] + self.dropout(self.bias)


def run_rank(rank, world_size, output_dir, count):
    torch.distributed.init_process_group(
        "gloo",
        init_method="file://" + str(Path(output_dir) / "rendezvous"),
        rank=rank,
        world_size=world_size,
    )
    try:
        dataset = InferenceDataset(count=count)
        loader = DataLoader(
            dataset, batch_size=2, sampler=range(rank, len(dataset), world_size)
        )
        run_inference(
            InferenceModel(),
            loader,
            RmseLoss(end_ind=2),
            output_dir,
            rank=rank,
            world_size=world_size,
        )
    finally:
        torch.distributed.destroy_process_group()


class InferenceTests(unittest.TestCase):
    def test_inference_trainer_does_not_construct_optimizer(self):
        from trainer import DDPTrainer

        model = InferenceModel()
        dataset = SimpleNamespace(
            background_normalization=None, target_normalization=None
        )
        loader = SimpleNamespace(dataset=dataset)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "checkpoint"
            checkpoint.touch()
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(model, "to", return_value=model))
                stack.enter_context(
                    mock.patch(
                        "trainer.DDP", return_value=SimpleNamespace(module=model)
                    )
                )
                load = stack.enter_context(
                    mock.patch.object(
                        DDPTrainer, "_load_weights_if_provided", return_value={}
                    )
                )
                for optimizer in ("Adam", "AdamW"):
                    stack.enter_context(
                        mock.patch(
                            f"trainer.torch.optim.{optimizer}",
                            side_effect=AssertionError("optimizer constructed"),
                        )
                    )
                trainer = DDPTrainer(
                    model,
                    0,
                    loader,
                    loader,
                    None,
                    folder,
                    0.001,
                    None,
                    0,
                    weights_path=str(checkpoint),
                    inference_only=True,
                )
                load.assert_called_once_with(str(checkpoint))
                self.assertFalse(hasattr(trainer, "opt"))

    def check_outputs(self, folder, dataset):
        folder = Path(folder)
        with (folder / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(
            [int(row["sample_index"]) for row in rows], list(range(len(dataset)))
        )
        self.assertEqual(len(list((folder / "samples").glob("*.npz"))), len(dataset))
        for index, row in enumerate(rows):
            expected_time = dataset.dates[dataset.index[index]].strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            self.assertEqual(row["timestamp"], expected_time)
            self.assertAlmostEqual(float(row["loss"]), 0.5)
            with np.load(
                folder / row["prediction_file"], allow_pickle=False
            ) as archive:
                self.assertEqual(archive["timestamp"].item(), expected_time)
                self.assertEqual(archive["target_mode"].item(), dataset.target_mode)
                self.assertEqual(archive["channel_order"].tolist(), ["tas", "sh"])
                self.assertEqual(archive["run_id"].item(), folder.name)
                self.assertEqual(archive["prediction"].shape, (1, 2, 3, 2))
                np.testing.assert_allclose(
                    archive["prediction"], archive["target"] + 0.5, equal_nan=True
                )
                difference = archive["analysis_prediction"] - archive["analysis_target"]
                np.testing.assert_allclose(
                    difference[..., 0][np.isfinite(difference[..., 0])], 1.0
                )
                np.testing.assert_allclose(difference[..., 1], 2.0)
                if dataset.target_mode == "increment":
                    np.testing.assert_allclose(
                        archive["analysis_prediction"],
                        archive["physical_prediction"] + archive["background"],
                        equal_nan=True,
                    )
        summary = json.loads((folder / "summary.json").read_text())
        self.assertEqual(summary["sample_count"], len(dataset))
        self.assertAlmostEqual(summary["mean_loss"], 0.5)
        self.assertEqual(summary["nonfinite_loss_count"], 0)
        np.testing.assert_allclose(summary["rmse"], [1.0, 2.0])
        self.assertEqual(summary["valid_count"], [5 * len(dataset), 6 * len(dataset)])

    def test_all_samples_batched_with_partial_last_batch(self):
        for mode in ("analysis", "increment"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                dataset = InferenceDataset(mode)
                model = InferenceModel()
                original_weights = model.bias.detach().clone()
                run_inference(
                    model,
                    DataLoader(dataset, batch_size=2),
                    RmseLoss(end_ind=2),
                    folder,
                )
                self.check_outputs(folder, dataset)
                torch.testing.assert_close(model.bias, original_weights)
                self.assertIsNone(model.bias.grad)

    def test_distributed_uneven_shards_and_empty_rank(self):
        for count in (5, 1):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as folder:
                torch.multiprocessing.spawn(run_rank, args=(2, folder, count), nprocs=2)
                self.check_outputs(folder, InferenceDataset(count=count))

    def test_actual_monthly_loader_across_month_boundary(self):
        # Reuse the existing tiny on-disk RTMA fixture, including normalization.
        from test_background_input import BackgroundInputTests

        fixture = BackgroundInputTests()
        fixture.setUp()
        try:
            dataset = fixture.dataset(
                background_input="raw", diff=False, include_physical_targets=True
            )
            with tempfile.TemporaryDirectory() as folder:
                summary = run_inference(
                    InferenceModel(),
                    DataLoader(dataset, batch_size=2),
                    RmseLoss(end_ind=5),
                    folder,
                )
                self.assertEqual(summary["sample_count"], 3)
                np.testing.assert_allclose(summary["rmse"], fixture.std * 0.5)
                with open(Path(folder) / "metrics.csv", newline="") as stream:
                    self.assertEqual(
                        [row["timestamp"] for row in csv.DictReader(stream)],
                        [
                            "2022-01-31T23:00:00Z",
                            "2022-02-01T00:00:00Z",
                            "2022-02-01T01:00:00Z",
                        ],
                    )
        finally:
            fixture.tearDown()

    def test_bad_prediction_cannot_produce_success_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = InferenceDataset()
            model = InferenceModel()
            with torch.no_grad():
                model.bias.fill_(float("inf"))
            with self.assertRaisesRegex(ValueError, "non-finite predictions"):
                run_inference(
                    model,
                    DataLoader(dataset, batch_size=2),
                    RmseLoss(end_ind=2),
                    folder,
                )
            self.assertFalse((Path(folder) / "summary.json").exists())

    def test_nonfinite_sample_loss_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = InferenceDataset()
            loss = mock.Mock(return_value=torch.tensor(float("nan")))
            summary = run_inference(
                InferenceModel(), DataLoader(dataset, batch_size=2), loss, folder
            )
            self.assertIsNone(summary["mean_loss"])
            self.assertEqual(summary["nonfinite_loss_count"], len(dataset))


if __name__ == "__main__":
    unittest.main()
