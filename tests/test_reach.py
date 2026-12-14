import unittest

import numpy as np

from reach_robustness.analysis import calculate
from reach_robustness.experiment import ActionDelay, Settings, make_env, make_manifest, observed_position, rollout


class ReachTest(unittest.TestCase):
    def test_delay_zero_padding_fifo_and_reset(self):
        delay = ActionDelay(2)
        first, second = np.ones(4), np.full(4, 2)
        np.testing.assert_array_equal(delay.apply(first), np.zeros(4))
        np.testing.assert_array_equal(delay.apply(second), np.zeros(4))
        np.testing.assert_array_equal(delay.apply(first), first)
        np.testing.assert_array_equal(delay.apply(first), second)
        delay.reset()
        np.testing.assert_array_equal(delay.apply(first), np.zeros(4))
        np.testing.assert_array_equal(ActionDelay(0).apply(second), second)

    def test_noise_is_repeatable_and_preserves_truth(self):
        truth = np.array([.1, .2, .3])
        a = np.random.default_rng(4)
        b = np.random.default_rng(4)
        noisy = observed_position(truth, a, .02)
        np.testing.assert_array_equal(noisy, observed_position(truth, b, .02))
        np.testing.assert_array_equal(truth, [.1, .2, .3])
        self.assertFalse(np.array_equal(noisy, truth))

    def test_cpu_smoke_and_repeatability(self):
        settings = Settings()
        with make_env(settings) as env:
            manifest = make_manifest(env, "smoke", settings)
            self.assertEqual(len(manifest["runs"]), 9)
            self.assertEqual(len({plan["init_state_id"] for plan in manifest["runs"]}), 3)
            rows = []
            for plan in manifest["runs"]:
                trace, second_trace = [], []
                result = rollout(env, plan, settings, trace.append)
                repeated = rollout(env, plan, settings, second_trace.append)
                self.assertEqual(result, repeated)
                self.assertEqual(len(trace), 50)
                self.assertTrue(result["truncated"])
                self.assertFalse(result["terminated"])
                np.testing.assert_allclose([x["next_position_m"] for x in trace],
                                           [x["next_position_m"] for x in second_trace], rtol=0, atol=1e-8)
                rows.append({"run_id": plan["run_id"], **result})
        result = calculate(manifest, rows, draws=100)
        self.assertTrue(all(v["valid"] == 3 for v in result["conditions"].values()))
        self.assertTrue(all(v["paired_n"] == 3 for v in result["comparisons"].values()))

    def test_paired_arithmetic_and_censoring(self):
        plans = [
            {"run_id": f"{condition}-{seed}", "condition_id": condition, "pair_id": str(seed), "max_steps": 50}
            for condition in ("clean", "action_delay") for seed in (0, 1, 2)
        ]
        outcomes = {"clean-0": True, "clean-1": False, "clean-2": True, "action_delay-0": False, "action_delay-1": False}
        records = [
            {"run_id": run_id, "status": "completed", "steps": 50, "truncated": True, "terminated": False, "success": success,
             "first_hit_step": 12 if success else None, "final_error_m": .02 if success else .1}
            for run_id, success in outcomes.items()
        ]
        summary = calculate({"preset": "fixture", "runs": plans}, records, draws=300)
        delay = summary["conditions"]["action_delay"]
        self.assertEqual((delay["missing"], delay["right_censored"]), (1, 2))
        self.assertEqual(summary["comparisons"]["action_delay"]["right_minus_clean_pp"], -50)
        self.assertEqual(summary["comparisons"]["action_delay"]["excluded_pairs"], ["2"])
