"""Deterministic checks on synthetic inputs. Run via unittest discovery."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import model
import run


class MechanismTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = dict(B=4, epochs=1, lr=0.003, S=3, rho=0.01, out=tmp.name,
                        H=6, d=4, replay=0.5, gate_worst=0.03, gate_cum=0.05)
        self.domains = [(str(i), np.full(512, i), np.full(129, i)) for i in range(3)]
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def test_benchmark_steps(self):
        size = 1_000_000 - run.validation_bytes(1_000_000)
        self.assertEqual(run.steps_per_epoch(size, 64), 240)

    def test_group_requires_matching_protocol_and_data(self):
        from summarize import read_result

        data = run.run_arm("A1", self.domains, self.cfg, 10)
        path = Path(self.cfg["out"]) / "A1" / "log.json"
        key = read_result(path)["group"]
        self.assertIsNotNone(key)
        data["cfg"]["gate_worst"] = 0.15
        run.save_report(path, data)
        self.assertNotEqual(key, read_result(path)["group"])
        del data["protocol"]
        run.save_report(path, data)
        self.assertIsNone(read_result(path)["group"])

    def test_arm_settings(self):
        log = run.run_arm("A2p", self.domains, self.cfg, 7)
        self.assertEqual(log["cfg"]["replay"], 0.)
        self.assertTrue(all(not stage["replay_sources"] for stage in log["stages"]))
        self.assertEqual(self.cfg["replay"], 0.5)
        with self.assertRaisesRegex(ValueError, "anchor-lam"):
            run.run_arm("A4", self.domains, self.cfg, 7)

    def test_gradients(self):
        for key, error in model.grad_check():
            self.assertLess(error, 1e-4, key)

    def test_last_window(self):
        x, y = run._batch(np.arange(65), 1, 64, np.random.default_rng(0))
        np.testing.assert_array_equal(x + 1, y)
        self.assertEqual(y[0, -1], 64)

    def test_odd_replay_rotates_without_shrinking_batch(self):
        self.assertEqual(run.replay_counts(64, 0.2, 2, 0), [7, 6])
        self.assertEqual(run.replay_counts(64, 0.2, 2, 1), [6, 7])
        self.assertEqual(run.replay_counts(64, 0, 2, 0), [])
        with patch.object(run, 'forward', wraps=model.forward) as forward:
            run.train(model.init_params(256, 4, 6), self.domains[2][1], None,
                      dict(self.cfg, B=64, replay=0.2), np.random.default_rng(5),
                      [d[1] for d in self.domains[:2]])
        x = forward.call_args.args[1]
        self.assertEqual(x.shape, (64, 64))
        np.testing.assert_array_equal(np.bincount(x[:, 0]), [7, 6, 51])

    def test_frozen_rejections_do_not_consume_budget(self):
        mem = run.SlotMem(1, 1, 1, 2)
        sample = (np.ones((1, 1)), np.array([9.]), np.array([0]))
        mem.write(*sample)
        mem.freeze_old(1)
        mem.write(*sample)
        self.assertEqual(mem.stat["written"], 1)
        self.assertEqual(mem.stat["frozen_rejected"], 1)
        mem.frozen[:] = False
        mem.write(*sample)
        mem.write(*sample)
        self.assertEqual(mem.stat, dict(written=2, evicted=1, frozen_rejected=1, budget_rejected=1))
        self.assertEqual(mem.cnt, 2)

    def test_gate_precision_and_first_baseline(self):
        def check(old, new=1., before=2.):
            return run.assess_gate({"a": before, "b": 2.}, {"a": old, "b": new},
                                   {"a": 2.}, "b", self.cfg)["rejected"]
        self.assertFalse(check(2.06))
        self.assertTrue(check(2.06001))
        self.assertTrue(check(2.11, before=2.06))
        self.assertTrue(check(2., new=2.))
        self.assertTrue(check(float("nan")))

    def test_reject_restores_params_memory_rng_and_replay(self):
        draws, sources = [], []

        def candidate(p, x, mem, cfg, rng, replay):
            draws.append(rng.random())
            sources.append([int(a[0]) for a in replay])
            p["bo"] += 1
            mem.write(np.ones((1, 6)), np.array([10.]), np.array([0]))

        with patch.object(run, "train", candidate), patch.object(run, "eval_bpc", return_value=(2., 2.)):
            report = run.run_arm("A3", self.domains, dict(self.cfg, freeze=0.5), 77)
        self.assertEqual(len(draws), 5)
        self.assertEqual(len(set(draws[1:])), 1)
        self.assertEqual(sources, [[], [0], [0], [0], [0]])
        self.assertEqual([s["written"] for s in report["stages"]], [1, 1, 1])
        for gate in report["gate"]:
            self.assertEqual(gate["action"], "rollback")
            self.assertEqual([r["memory"]["written"] for r in gate["attempts"]], [2, 2])
        root = Path(self.cfg["out"]) / "A3"
        for prefix in ("params", "mem"):
            with np.load(root / f"{prefix}_s0.npz") as start, np.load(root / f"{prefix}_s2.npz") as end:
                for key in start.files:
                    np.testing.assert_array_equal(start[key], end[key])

    def test_retry_commits_once(self):
        mem = run.SlotMem(1, 1, 1, 5)
        rng = np.random.default_rng(22)
        scores = [{"a": 2., "b": 3.}, {"a": 2.4, "b": 2.}, {"a": 2.01, "b": 2.}]
        def candidate(p, x, mem, cfg, rng, replay):
            p["w"] += cfg["lr"]
            mem.write(np.ones((1, 1)), np.array([9.]), np.array([0]))
        with patch.object(run, "train", candidate), patch.object(run, "parameter_scores", side_effect=scores):
            p, committed, _, gate = run.gated_update({"w": np.zeros(1)}, mem, rng, [], [],
                                                     [("a", []), ("b", [])], {"a": 2.}, self.cfg)
        self.assertEqual(gate["action"], "accept_retry")
        self.assertEqual(p["w"][0], self.cfg["lr"] / 2)
        self.assertEqual(committed.stat["written"], 1)
        self.assertEqual(mem.stat["written"], 0)

    def test_holdout_cannot_change_decisions_or_weights(self):
        def experiment(label):
            report = run.run_arm("A3", self.domains, self.cfg, 7, [("test", np.full(129, label))])
            with np.load(Path(self.cfg["out"]) / "A3" / "params_s2.npz") as data:
                weights = dict(data)
            json.dumps(report, allow_nan=False)
            return report, weights
        first, a = experiment(4)
        second, b = experiment(5)
        self.assertEqual(first["gate"], second["gate"])
        self.assertNotEqual(first["holdout_inputs"], second["holdout_inputs"])
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_slots_do_not_change_parameter_updates(self):
        a = model.init_params(256, 4, 6, seed=3)
        b = {key: value.copy() for key, value in a.items()}
        for params, mem in [(a, None), (b, run.SlotMem(3, 6, 0.01, 5))]:
            run.train(params, self.domains[0][1], mem, self.cfg, np.random.default_rng(4))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


if __name__ == "__main__":
    unittest.main()
