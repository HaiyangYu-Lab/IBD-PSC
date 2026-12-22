import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn

from ibd_psc import evaluate, score, summarize
from ibd_psc.__main__ import inputs, parse


class TestDetector(unittest.TestCase):
    def test_unpaired_inputs_rejected_before_scoring(self):
        class FakeData:
            targets = [1] * 1500

            def __len__(self):
                return len(self.targets)

            def __getitem__(self, i):
                return torch.zeros(3, 32, 32), 1

        args = parse('--data d --poison p --benign b --backdoored a --output o.json --ids 2'.split())
        for rows, reason in [([(torch.zeros(3, 32, 32), 0, 1, 1)] * 1499, 'aligned'),
                             ([(torch.zeros(3, 31, 32), 0, 1, 1)] * 1500, 'Invalid poison')]:
            with patch('ibd_psc.__main__.datasets.CIFAR10', return_value=FakeData()), \
                    patch('torch.load', return_value=rows), self.assertRaisesRegex(ValueError, reason):
                inputs(args)

    def test_model_ranking_and_raw_threshold(self):
        rows = [dict(label=label, auc=auc, tpr=0, fpr=0, clean_accuracy=1, target_rate=0)
                for label, auc in [(0, .45), (0, .7), (1, .55), (1, .71)]]
        result = summarize(rows)
        self.assertEqual(result['model_auc'], .75)
        self.assertEqual(result['benign']['flag_rate'], 0)
        self.assertEqual(result['backdoored']['flag_rate'], .5)

    def test_config(self):
        args = parse('--data d --poison p --benign b --backdoored a --output o.json --ids 2 3'.split())
        self.assertEqual((args.ids, args.seed), ([2, 3], 42))

    def test_saturated_suffix(self):
        net = nn.Sequential(nn.BatchNorm2d(2), nn.BatchNorm2d(2), nn.Flatten()).eval()
        x = torch.eye(2).reshape(2, 2, 1, 1)
        values, pred, k = score(net, x, torch.arange(2), x)
        self.assertEqual(k, 1)
        self.assertEqual(pred.tolist(), [0, 1])
        torch.testing.assert_close(values, (net(x) * 2.25).softmax(1).max(1).values)
        torch.testing.assert_close(net[0].weight, torch.ones(2))

    @torch.no_grad()
    def test_suffix_matches_independent_copies(self):
        net = nn.Sequential(*(nn.BatchNorm2d(2) for _ in range(8)), nn.Flatten()).eval()
        for i in range(8):
            net[i].bias[0] = i / 100
        x = torch.eye(2).reshape(2, 2, 1, 1)
        values, pred, k = score(net, x, torch.tensor([1, 0]), x)
        self.assertEqual(k, 1)
        reference = []
        for length in range(2, 7):
            other = copy.deepcopy(net)
            for layer in list(other.children())[8-length:8]:
                layer.weight.mul_(1.5)
                layer.bias.mul_(1.5)
            reference.append(other(x).softmax(1)[torch.arange(2), pred])
        torch.testing.assert_close(values, torch.stack(reference).mean(0))

    def test_calibration_excluded(self):
        cal, test = torch.zeros(128), torch.ones(256)
        with patch('ibd_psc.score', return_value=(torch.cat([test * 0, test]), torch.zeros(512), 1)) as fn:
            row = evaluate(None, cal, cal, test, test, test)
        self.assertEqual(len(fn.call_args.args[-1]), 512)
        self.assertEqual((row['fpr'], row['tpr'], row['auc']), (0, 1, 1))
