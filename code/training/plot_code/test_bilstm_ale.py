"""Scientific regressions for sequence ALE, physical units and label weighting."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from plot_ale import (DRIVER_NAMES, PLOTTED_FEATURES, checkpoint_identity, continuous_ale,
                      predict_targets, predict_parent_targets, quantile_bins, unet_identity)


class SequenceALETests(unittest.TestCase):
    def test_bidirectional_base_uses_future_months(self):
        from alpha_earth import Base_LSTM
        from config import Config

        config = Config()
        self.assertEqual((config.input_size, config.seq_len, config.base_epochs, config.seed),
                         (15, 12, 80, 42))
        torch.manual_seed(42)
        torch.set_num_threads(2)
        model = Base_LSTM(config).eval()
        values = torch.randn(2, 12, 15, requires_grad=True)
        _, prediction = model(values)
        self.assertEqual(tuple(prediction.shape), (2, 12))
        self.assertEqual(model.head.in_features, 128)
        prediction[:, 0].sum().backward()
        self.assertGreater(torch.count_nonzero(values.grad[:, 1:]).item(), 0)

    def test_incomplete_or_mismatched_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix='ale-identity-') as directory:
            checkpoint = Path(directory) / 'model.pth'
            checkpoint.write_bytes(b'saved weights')
            metadata = dict(status='complete',
                            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            input_size=15, driver_names=DRIVER_NAMES,
                            sequence_length=12, bidirectional=True)
            def write(**changes):
                checkpoint.with_suffix('.json').write_text(json.dumps({**metadata, **changes}))
            write()
            self.assertEqual(checkpoint_identity(checkpoint)[1], metadata['checkpoint_sha256'])
            for changes in (dict(status='training'), dict(checkpoint_sha256='stale'),
                            dict(input_size=17), dict(bidirectional=False)):
                write(**changes)
                with self.assertRaises(ValueError):
                    checkpoint_identity(checkpoint)

    def test_linear_ale_has_exact_empirical_center(self):
        values = np.repeat(np.arange(31, dtype=float), np.arange(1, 32) * 10)
        curve = continuous_ale(values, lambda x: -2.5 * x + 7, 20)
        self.assertGreater(len(curve['counts']), 10)
        np.testing.assert_allclose(curve['effect'], -2.5 * (curve['grid'] - values.mean()), atol=1e-12)
        self.assertEqual(curve['counts'].sum(), len(values))

    def test_constant_feature_has_no_effect(self):
        values = np.ones(80)
        curve = continuous_ale(values, lambda x: x + 10, 20)
        np.testing.assert_array_equal(curve['effect'], [0.])

    def test_only_continuous_panels_but_all_model_inputs_retained(self):
        self.assertEqual(len(DRIVER_NAMES), 15)
        self.assertEqual(PLOTTED_FEATURES, [0, 1, 2, 3, 5, 6, 9, 10, 11, 12, 13, 14])

    def test_paired_checkpoint_requires_the_current_base(self):
        with tempfile.TemporaryDirectory() as directory:
            unet = Path(directory) / 'unet.pth'
            unet.write_bytes(b'weights')
            unet.with_suffix('.json').write_text(json.dumps({'base_checkpoint_sha256': 'current'}))
            self.assertEqual(unet_identity(unet, 'current')[1], hashlib.sha256(b'weights').hexdigest())
            with self.assertRaisesRegex(ValueError, 'different Base checkpoint'):
                unet_identity(unet, 'previous')

    def test_monthly_and_static_scope_and_month_specific_flux(self):
        class ToySequence(torch.nn.Module):
            def forward(self, x):
                result = (x[:, :, 10] + 2 * x[:, :, 0]
                          + x[:, :, 10].sum(1)[:, None] + x[:, :, 0].sum(1)[:, None])
                return x, result

        inputs = torch.arange(2 * 12 * 15, dtype=torch.float32).reshape(2, 12, 15) / 100
        original = inputs.clone()
        rows, months = np.array([0, 1]), np.array([2, 7])
        stats = dict(x_mean=np.zeros(15), x_std=np.ones(15),
                     y_mean=np.arange(12), y_std=np.arange(1, 13))
        new = np.array([3., 4.])
        args = (ToySequence(), inputs, rows, months, stats, torch.device('cpu'), 2)
        baseline = predict_targets(*args)
        monthly = predict_targets(*args, feature=10, values=new)
        static = predict_targets(*args, feature=0, values=new, static=True)
        monthly_change = 2 * (new - inputs[rows, months, 10].numpy())
        static_change = (2 * (new - inputs[rows, months, 0].numpy())
                         + 12 * new - inputs[:, :, 0].sum(1).numpy())
        np.testing.assert_allclose(monthly - baseline, monthly_change * stats['y_std'][months], rtol=1e-5)
        np.testing.assert_allclose(static - baseline, static_change * stats['y_std'][months], rtol=1e-5)
        self.assertTrue(torch.equal(inputs, original))

    def test_bins_keep_every_observation_and_both_tails(self):
        precipitation = np.repeat(np.arange(20, dtype=float), 50)
        edges, membership, counts = quantile_bins(precipitation)
        self.assertEqual(membership[0], 0)
        self.assertEqual(membership[-1], len(counts) - 1)
        self.assertEqual(counts.sum(), len(precipitation))
        self.assertEqual((edges[0], edges[-1]), (0., 19.))

    def test_spatial_endpoints_match_full_recomputation_and_keep_context(self):
        from train_residual_downscaler import base_lstm_for_tiles

        class ToyBase(torch.nn.Module):
            def forward(self, x):
                return x, x[:, :, 10] + 2*x[:, :, 0] + x.sum((1, 2))[:, None]

        class ToyUNet(torch.nn.Module):
            def forward(self, base, drivers, ae):
                # Spatial means emulate GroupNorm's dependence on the entire window.
                result = base + .3*drivers[:, 10:11] + ae[:, :1]
                result = result + drivers.mean((1, 2, 3))[:, None, None, None]
                return result, result-base, torch.ones_like(base)

        torch.manual_seed(42)
        drivers = torch.randn(12, 15, 8, 8)
        parent = torch.zeros(8, 8, dtype=torch.bool)
        parent[2:4, 3:5] = True
        sequence = torch.randn(12, 15)
        ae = torch.randn(64, 8, 8)
        base_model, unet = ToyBase(), ToyUNet()
        original = drivers.clone()
        background = base_lstm_for_tiles(base_model, drivers[None])[0]
        changes = [(None, 2, None), (10, 2, 3.), (0, 7, -2.)]
        rows, cols = torch.tensor([2, 3]), torch.tensor([3, 4])
        actual = predict_parent_targets(base_model, unet, drivers, background, ae,
                                        parent, sequence, changes, rows, cols)
        for i, (feature, month, value) in enumerate(changes):
            changed_sequence = sequence.clone()
            if feature is not None:
                if feature < 10:
                    changed_sequence[:, feature] = value
                else:
                    changed_sequence[month, feature] = value
            full = drivers.clone()
            full[:, :, parent] = changed_sequence[:, :, None]
            base = base_lstm_for_tiles(base_model, full[None])[0]
            final = unet(base[month:month+1], full[month:month+1], ae[None])[0]
            expected = torch.stack([base[month, 0, rows, cols], final[0, 0, rows, cols]], dim=-1)
            torch.testing.assert_close(actual[i], expected)
        torch.testing.assert_close(drivers, original)


if __name__ == '__main__':
    unittest.main()
