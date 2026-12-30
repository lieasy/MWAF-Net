"""Regression checks for the two compact models, with no dataset or GPU."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from mwaf.compact import CompactMWAFNet
from mwaf.data import TASKS
from mwaf.engine import _checkpoint_meta, _new_model, load_checkpoint, read_config
from scripts.profile_model import measure


ROOT = Path(__file__).resolve().parents[1]


class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_profiles(self):
        for classes, r5, total, active in [(2, False, 1682696, 1117064),
                                            (3, False, 1682825, 1117193),
                                            (5, False, 1683083, 1117451),
                                            (5, True, 1115691, 746667)]:
            with self.subTest(classes=classes, r5=r5):
                model = CompactMWAFNet(classes, no_post_fusion=r5)
                counts = measure(model)
                self.assertEqual((counts["registered"], counts["active"]), (total, active))
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), active)

    def test_config_and_checkpoint_round_trip(self):
        data = dict(task="clean_multiclass", class_names=TASKS["clean_multiclass"],
                    target_sr=1000, segment_seconds=1.5, min_seconds=1, global_normalization=None)
        x = torch.randn(2, 1, 1500)
        for name in ("compact_r0", "compact_r5", "clean_multiclass"):
            with self.subTest(config=name), TemporaryDirectory() as temp:
                config = read_config(ROOT / "configs" / (name + ".yaml"))
                model = _new_model(5, config["model"]).eval()
                meta = _checkpoint_meta(model, config, data)
                path = Path(temp) / "example.pt"
                torch.save(dict(**meta, members=[{"state_dict": model.state_dict()}],
                                class_bias=[0.] * 5), path)
                loaded, _, _ = load_checkpoint(path, "cpu")
                with torch.no_grad():
                    torch.testing.assert_close(model(x), loaded.models[0](x), rtol=0, atol=0)

    def test_initialisation_is_not_a_forward_input(self):
        model = CompactMWAFNet().eval()
        x = torch.randn(1, 1, 1500)
        with torch.no_grad():
            ref = model(x)
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    self.assertRegex(name, r"\.(scale|shift)[123]$")
                    p.zero_()
            torch.testing.assert_close(ref, model(x), rtol=0, atol=0)
