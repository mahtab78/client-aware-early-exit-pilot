import unittest

import numpy as np
import torch

from early_exit.benchmark import calibrate, infer, route_macs, stage_macs
from early_exit.model import FULL_DEPTH, INPUT_SIZE, AlexNet, BranchyAlexNet
from early_exit.train import fedavg


class CalibrationTests(unittest.TestCase):
    def test_full_path_does_not_pay_for_early_heads(self):
        stages = dict(first=20, first_head=2, middle=30, middle_head=3, last=40, final_head=5)
        self.assertEqual(route_macs(stages, FULL_DEPTH)[2], 95)
        np.testing.assert_array_equal(route_macs(stages, (0.75, 1.01)), [22, 55, 100])

    def test_a_shared_rule_must_pass_both_clients_recall_constraints(self):
        stages = dict(first=10, first_head=1, middle=25, middle_head=1, last=30, final_head=5)
        labels = np.array([0, 1])
        confidence = np.array([[0.9, 0.9], [0.9, 0.9]], dtype=np.float32)
        easy = confidence, np.array([[0, 0, 0], [1, 1, 1]]), labels
        hard = confidence, np.array([[0, 0, 0], [0, 0, 1]]), labels
        self.assertEqual(calibrate([easy], stages, 0, 0)[0], 0.5)
        self.assertEqual(calibrate([hard], stages, 0, 0), FULL_DEPTH)
        self.assertEqual(calibrate([easy, hard], stages, 0, 0), FULL_DEPTH)


class AggregationTests(unittest.TestCase):
    def test_weights_follow_data_sizes_and_batch_counter_remains_integer(self):
        small = {"weight": torch.tensor([1.0]), "batches": torch.tensor(3)}
        large = {"weight": torch.tensor([5.0]), "batches": torch.tensor(5)}
        result = fedavg([(small, 1), (large, 3)], small)
        torch.testing.assert_close(result["weight"], torch.tensor([4.0]))
        torch.testing.assert_close(result["batches"], torch.tensor(5))
        self.assertEqual(small["weight"].item(), 1.0)


class ArchitectureTests(unittest.TestCase):
    def test_static_and_branchy_full_depth_costs_match_the_model_design(self):
        torch.set_num_threads(1)
        for model, total in ((AlexNet(), 200_482_816), (BranchyAlexNet(), 172_165_120)):
            stages = stage_macs(model.eval())
            self.assertEqual(route_macs(stages, FULL_DEPTH)[2], total)


class RoutingTests(unittest.TestCase):
    def test_routing_skips_layers_and_matches_the_corresponding_head(self):
        torch.set_num_threads(1)
        model = BranchyAlexNet().eval()
        x = torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE)
        with torch.inference_mode():
            expected = model.all_exits(x)
            self.assertGreater(stage_macs(model)["last"], 0)
            called = []
            hooks = [module.register_forward_hook(
                lambda *_args, name=name: called.append(name))
                for name, module in model.named_children()]
            try:
                for rule, want, stages in (
                        ((0.5, 0.5), 0, ["first", "first_head"]),
                        ((1.01, 0.5), 1, ["first", "first_head", "middle", "middle_head"]),
                        (FULL_DEPTH, 2, ["first", "middle", "last", "final_head"])):
                    called.clear()
                    logits, exit_index = infer(model, x, rule)
                    self.assertEqual(exit_index, want)
                    self.assertEqual(called, stages)
                    torch.testing.assert_close(logits, expected[want])
            finally:
                for hook in hooks:
                    hook.remove()


if __name__ == "__main__":
    unittest.main()
