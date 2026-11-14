"""Scientific regressions for sequence ALE, physical units and label weighting."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from plot_ale import (DRIVER_NAMES, association, categorical_ale, checkpoint_identity, continuous_ale,
                      predict_targets, quantile_bins)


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

    def test_nominal_transition_pools_both_categories(self):
        raw = np.zeros((12, len(DRIVER_NAMES)))
        raw[:, 4] = np.repeat([5., 40.], [4, 8])
        raw[:, 0] = np.repeat([1., 10.], [4, 8])
        curve = categorical_ale(raw, 4, list(range(len(DRIVER_NAMES))),
                                lambda values, selected: values * raw[selected, 0])
        difference = 35 * raw[:, 0].mean()
        expected = {5.: -difference * 8 / 12, 40.: difference * 4 / 12}
        np.testing.assert_allclose(curve['effect'], [expected[x] for x in curve['grid']], atol=1e-12)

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

    def test_bins_preserve_labels_sign_and_weighted_mean(self):
        precipitation = np.repeat(np.arange(20, dtype=float), 50)
        observed = np.linspace(-2, 1, len(precipitation))
        edges, membership, counts = quantile_bins(precipitation)
        curve = association(precipitation, observed, observed + .3, edges)
        self.assertEqual(membership[0], 0)
        self.assertEqual(membership[-1], len(counts) - 1)
        self.assertEqual(counts.sum(), len(observed))
        np.testing.assert_array_equal(curve['counts'], counts)
        np.testing.assert_allclose(curve['predicted'] - curve['observed'], .3)
        np.testing.assert_allclose(np.average(curve['observed'], weights=counts), observed.mean())
        selected = precipitation == 0
        sparse = association(precipitation, observed, observed, edges, selected)
        self.assertTrue(np.isnan(sparse['observed'][sparse['counts'] == 0]).all())


if __name__ == '__main__':
    unittest.main()
