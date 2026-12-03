import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

from qps_controller import QPSController, load_results
from validate_qps import OfferedSignals, OracleController, reset, trace


def signals(now, qps, cv=0, drafted=64):
    return SimpleNamespace(now=now, qps=qps, arrival_cv=cv, max_k=3,
                           drafted_by_position=(drafted,),
                           acceptance=0.8 if drafted else None)


class QPSTests(unittest.TestCase):
    def policy(self):
        return QPSController(consecutive=1, dwell_seconds=0)

    def test_measured_regimes(self):
        for qps, cv, expected in ((64, 0, 1), (128, 0, 3),
                                  (64, 4, 2), (128, 4, 3), (192, 4, 2)):
            with self.subTest(qps=qps, cv=cv):
                self.assertEqual(self.policy().forward(signals(0, qps, cv)), expected)

    def test_hold_near_tie(self):
        p = self.policy()
        self.assertEqual(p.forward(signals(0, 128)), 3)
        # At 144 QPS k=2 beats k=3 by only 0.03%.
        self.assertEqual(p.forward(signals(1, 144)), 3)

    def test_insufficient_evidence_and_outside_range(self):
        for s in (signals(0, 192, drafted=0), signals(0, 300),
                  signals(0, 192, cv=None)):
            self.assertEqual(self.policy().forward(s), 1)

    def test_persistence_and_dwell(self):
        p = QPSController()
        self.assertEqual(p.forward(signals(0, 128)), 1)
        self.assertEqual(p.forward(signals(0.5, 128)), 1)
        self.assertEqual(p.forward(signals(1, 128)), 3)

    def test_burst_hysteresis(self):
        p = self.policy()
        p.forward(signals(0, 64, 2))
        p.forward(signals(1, 64, 1))
        self.assertEqual(p.traffic, 'bursty')
        p.forward(signals(2, 64, 0.5))
        self.assertEqual(p.traffic, 'steady')


    def test_qps_changes_select_one_three_one(self):
        p = QPSController()
        outputs = [p.forward(signals(t, q)) for t, q in
                   ((0, 64), (1, 192), (1.1, 192), (1.2, 192),
                    (2.2, 64), (2.3, 64), (2.4, 64))]
        self.assertEqual(outputs, [1, 1, 1, 3, 3, 3, 1])

    def test_traffic_changes_select_three_two_three(self):
        p = QPSController()
        outputs = [p.forward(signals(t, 192, cv)) for t, cv in
                   ((0, 0), (0.5, 0), (1, 0),
                    (2, 4), (2.1, 4), (2.2, 4),
                    (3.2, 0), (3.3, 0), (3.4, 0))]
        self.assertEqual(outputs, [1, 1, 3, 3, 3, 2, 2, 2, 3])

    def test_interrupted_candidates_do_not_accumulate(self):
        p = QPSController()
        for t, q in ((0, 128), (1, 64), (2, 128), (3, 64), (4, 128)):
            self.assertEqual(p.forward(signals(t, q)), 1)
        self.assertEqual(p.forward(signals(5, 128)), 1)
        self.assertEqual(p.forward(signals(6, 128)), 3)

    def test_evidence_boundary(self):
        p = self.policy()
        self.assertEqual(p.forward(signals(0, 192, drafted=31)), 1)
        self.assertEqual(p.forward(signals(1, 192, drafted=32)), 3)

    def test_custom_calibration_table(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.md"
            path.write_text(Path(__file__).with_name(
                "eagle3_qps_grid_results.md").read_text().replace(
                    "3,093.09", "2,900.00", 1))
            tables = load_results(path)
            self.assertEqual(tables["steady"][64][0], 2900)
            self.assertEqual(QPSController(results_path=path).tables, tables)

    def test_offered_signal_steady_and_bursty(self):
        prompts = [(str(i), []) for i in range(256)]
        steady = OfferedSignals(trace(prompts, [(64, 1)]))
        steady.update(1.5)
        self.assertAlmostEqual(steady.cv, 0)
        self.assertGreater(steady.qps, 0)
        bursty = OfferedSignals(trace(prompts, [(64, 16)]))
        bursty.update(0.3)
        self.assertGreater(bursty.cv, 1.5)

    def test_oracle_uses_measured_phase_winner(self):
        oracle = OracleController({0: 1, 1: 3})
        self.assertEqual(oracle.forward(signals(0, 64)), 1)
        oracle.set_phase(1)
        self.assertEqual(oracle.forward(signals(1, 128)), 3)
        self.assertTrue(oracle.last_selection["changed"])

    def test_fixed_mode_does_not_need_a_calibration_table(self):
        scheduler = SimpleNamespace(
            draft_acceptance_history=SimpleNamespace(clear=lambda: None),
            draft_arrival_history=SimpleNamespace(arrivals=[]),
        )
        state = dict(
            decisions=[], proposals=[], steps=[], decision_us=[],
            scheduler=scheduler,
        )
        reset(state, 1)
        self.assertIsNone(state["policy"])


if __name__ == '__main__':
    unittest.main()
