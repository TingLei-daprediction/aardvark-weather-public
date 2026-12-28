"""Data-free CPU precision regressions for every shared SetConv mode."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aardvark"))
from set_convs import convDeepSet


def gaussian(a, b, scale):
    """Independent scalar-double reference, including padded coordinates."""
    if math.isnan(a) or math.isnan(b):
        return 0.0
    return math.exp(-0.5 * ((a - b) / scale) ** 2)


def reference_encoding(mode, x_in, values, x_out, scale, density_channel):
    """Small explicit sums, independent of the production einsum paths."""
    batch, channels = values.shape[:2]
    if mode == "OnToOff":
        positions = [(i,) for i in range(x_out[0].shape[1])]
        shape = (batch, channels + int(density_channel), len(positions))
    else:
        positions = [
            (i, j)
            for i in range(x_out[0].shape[1])
            for j in range(x_out[1].shape[1])
        ]
        shape = (
            batch,
            channels + int(density_channel),
            x_out[0].shape[1],
            x_out[1].shape[1],
        )
    result = torch.zeros(shape, dtype=torch.float64)
    for row in range(batch):
        for position in positions:
            if mode == "OffToOn":
                sources = [(i,) for i in range(x_in[0].shape[1])]
            else:
                sources = [
                    (i, j)
                    for i in range(x_in[0].shape[1])
                    for j in range(x_in[1].shape[1])
                ]
            density = 0.0
            numerator = [0.0] * channels
            for source in sources:
                out_lon = position[0]
                out_lat = position[0] if mode == "OnToOff" else position[1]
                in_lat = source[0] if mode == "OffToOn" else source[1]
                weight = gaussian(
                    float(x_in[0][row, source[0]]),
                    float(x_out[0][row, out_lon]),
                    scale,
                ) * gaussian(
                    float(x_in[1][row, in_lat]),
                    float(x_out[1][row, out_lat]),
                    scale,
                )
                features = [
                    float(values[(row, channel) + source])
                    for channel in range(channels)
                ]
                if not math.isnan(features[0]):
                    density += weight
                for channel, value in enumerate(features):
                    if not math.isnan(value):
                        numerator[channel] += weight * value
            normalized = [v / min(max(density, 1e-6), 1e5) for v in numerator]
            if density_channel:
                normalized.insert(0, density)
            result[(row, slice(None)) + position] = torch.tensor(
                normalized, dtype=torch.float64
            )
    return result


class SetConvPrecisionTests(unittest.TestCase):
    def layer(self, mode="OffToOn", density_channel=True):
        return convDeepSet(
            2e-4, mode, device="cpu", density_channel=density_channel
        )

    def test_nearby_float32_longitudes_match_float64_reference(self):
        a = torch.tensor([[0.7298, 0.73, 0.7302]], dtype=torch.float32)
        b = torch.tensor([[0.7299, 0.7301, 0.7302]], dtype=torch.float32)
        layer = self.layer()
        actual = layer.pw_dists2(a.unsqueeze(-1), b.unsqueeze(-1))
        expected = (a.double().unsqueeze(-1) - b.double().unsqueeze(-2)) ** 2
        torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-14)
        self.assertGreater(float(actual[0, 1, 1]), 0.0)
        weights = layer.compute_weights(a, b)
        scale = float(layer.init_ls.detach()[0])
        expected_weights = torch.exp(-0.5 * expected / scale**2)
        torch.testing.assert_close(
            weights.double(), expected_weights, rtol=2e-6, atol=1e-8
        )
        self.assertTrue(bool(((weights >= 0) & (weights <= 1)).all()))

    def test_exact_diagonal_and_multidimensional_distances(self):
        points = torch.tensor(
            [[[0.73, 0.096], [0.7302, 0.0961], [0.7298, 0.0962]]]
        )
        actual = self.layer().pw_dists2(points, points)
        expected = torch.tensor(
            [
                [
                    [math.dist(a, b) ** 2 for b in points[0].double().tolist()]
                    for a in points[0].double().tolist()
                ]
            ],
            dtype=torch.float64,
        )
        torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-14)
        self.assertTrue(torch.equal(actual.diagonal(dim1=-2, dim2=-1), torch.zeros(1, 3)))
        self.assertTrue(torch.equal(actual, actual.transpose(-1, -2)))

    def test_translation_invariance_for_exactly_representable_coordinates(self):
        a = torch.tensor([[[0.0], [1.0 / 8192], [3.0 / 8192]]])
        b = torch.tensor([[[2.0 / 8192], [4.0 / 8192]]])
        layer = self.layer()
        torch.testing.assert_close(
            layer.pw_dists2(a + 0.75, b + 0.75),
            layer.pw_dists2(a, b),
            rtol=0,
            atol=0,
        )

    def test_coordinate_gradients(self):
        a = torch.tensor([[[0.73], [0.7302]]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([[[0.7301], [0.7299]]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(self.layer().pw_dists2, (a, b)))

    def test_empty_pairwise_shapes(self):
        result = self.layer().pw_dists2(torch.empty(2, 0, 1), torch.empty(2, 3, 1))
        self.assertEqual(result.shape, (2, 0, 3))

    def test_batched_pairwise_distances(self):
        a = torch.tensor([[[0.73], [0.7302]], [[0.096], [0.0962]]])
        b = torch.tensor([[[0.7301], [0.0961], [0.5]]])
        actual = self.layer().pw_dists2(a, b)
        expected = (a.double().unsqueeze(-2) - b.double().unsqueeze(-3)).square().sum(-1)
        self.assertEqual(actual.shape, (2, 2, 3))
        torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-14)

    def test_every_mode_and_density_option_against_scalar_reference(self):
        station = [
            torch.tensor([[0.7298, 0.73, 0.7302, float("nan")]]),
            torch.tensor([[0.0959, 0.0961, 0.0962, float("nan")]]),
        ]
        grid = [
            torch.tensor([[0.7299, 0.7301, 0.7302]]),
            torch.tensor([[0.096, 0.0962]]),
        ]
        target_grid = [
            torch.tensor([[0.73, 0.7302]]),
            torch.tensor([[0.0959, 0.0961, 0.0963]]),
        ]
        station_values = torch.tensor(
            [[[0.2, -0.3, 0.5, float("nan")], [1.0, 2.0, 3.0, float("nan")]]]
        )
        grid_values = torch.tensor(
            [[[[0.2, -0.3], [0.5, 0.7], [0.1, -0.1]],
              [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]]
        )
        cases = [
            ("OffToOn", station, station_values, target_grid),
            ("OnToOn", grid, grid_values, target_grid),
            ("OnToOff", grid, grid_values, station),
        ]
        for mode, x_in, values, x_out in cases:
            for density_channel in (False, True):
                with self.subTest(mode=mode, density=density_channel):
                    layer = self.layer(mode, density_channel)
                    expected = reference_encoding(
                        mode, x_in, values, x_out,
                        float(layer.init_ls.detach()[0]), density_channel,
                    )
                    actual = layer(
                        [x.clone() for x in x_in],
                        values.clone(),
                        [x.clone() for x in x_out],
                    )
                    torch.testing.assert_close(
                        actual.double(), expected, rtol=3e-6, atol=3e-7
                    )
                    self.assertTrue(bool(torch.isfinite(actual).all()))


if __name__ == "__main__":
    unittest.main()
