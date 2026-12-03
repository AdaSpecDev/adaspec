"""Provisional Qwen3-8B/EAGLE-3 H100 policy from the published QPS sweep.

Requires the sibling vLLM checkout's ControllerSignals scheduler hook.
Acceptance is an evidence gate only: the sweep published no acceptance cutoffs.
"""

import math
from pathlib import Path


def load_results(path=None):
    path = path or Path(__file__).with_name("eagle3_qps_grid_results.md")
    tables = {"steady": {}, "bursty": {}}
    traffic = "steady"
    for line in path.read_text().splitlines():
        if line.startswith("## Bursts"):
            traffic = "bursty"
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace("**", "").replace(",", "")
                 for c in line.strip("|").split("|")]
        if cells[0].isdigit():
            tables[traffic][int(cells[0])] = tuple(map(float, cells[1:4]))
    if any(not table for table in tables.values()):
        raise ValueError("Missing steady or bursty measurements")
    return tables


class QPSController:
    """Nearest measured QPS; hold on near ties and outside the measured range.

    Burst classification uses interarrival CV with enter/exit hysteresis.
    These detector and stability defaults are engineering choices, not fitted
    thresholds. No extrapolation to K=0, K>3, or unseen QPS ranges is performed.
    """

    def __init__(self, *, gain_margin=0.005, min_drafts=32, consecutive=3,
                 dwell_seconds=1.0, burst_enter=1.5, burst_exit=0.75,
                 results_path=None):
        if not math.isfinite(gain_margin) or gain_margin < 0:
            raise ValueError("gain_margin must be finite and nonnegative")
        if any(type(n) is not int or n < 1 for n in (min_drafts, consecutive)):
            raise ValueError("Counts must be positive integers")
        if not math.isfinite(dwell_seconds) or dwell_seconds < 0:
            raise ValueError("dwell_seconds must be finite and nonnegative")
        if not 0 <= burst_exit < burst_enter < math.inf:
            raise ValueError("Invalid burst hysteresis")
        self.results_path = results_path
        self.tables = load_results(results_path)
        self.gain_margin = gain_margin
        self.min_drafts = min_drafts
        self.consecutive = consecutive
        self.dwell_seconds = dwell_seconds
        self.burst_enter, self.burst_exit = burst_enter, burst_exit
        self.k = 1
        self.traffic = "steady"
        self.entered_at = None
        self.pending = None
        self.matches = 0

    def forward(self, signals):
        if signals.max_k < 3:
            raise ValueError("The measured policy requires max_k >= 3")
        if self.entered_at is None:
            self.entered_at = signals.now
        cv = signals.arrival_cv
        previous_traffic = self.traffic
        if cv is not None:
            if cv >= self.burst_enter:
                self.traffic = "bursty"
            elif cv <= self.burst_exit:
                self.traffic = "steady"
        if previous_traffic != self.traffic:
            self.pending, self.matches = None, 0
        table = self.tables[self.traffic]
        candidate = self.k
        if (cv is not None and min(table) <= signals.qps <= max(table)
                and sum(signals.drafted_by_position) >= self.min_drafts
                and signals.acceptance is not None):
            qps = min(table, key=lambda q: (abs(q - signals.qps), q))
            rates = table[qps]
            best = max(range(1, 4), key=lambda k: rates[k - 1])
            if rates[best - 1] > rates[self.k - 1] * (1 + self.gain_margin):
                candidate = best
        changed, previous_k = False, self.k
        if candidate == self.k:
            self.pending, self.matches = None, 0
        else:
            self.matches = self.matches + 1 if self.pending == candidate else 1
            self.pending = candidate
            if (self.matches >= self.consecutive
                    and signals.now - self.entered_at >= self.dwell_seconds):
                self.k = candidate
                self.entered_at = signals.now
                self.pending, self.matches = None, 0
                changed = True
        self.last_selection = dict(
            changed=changed,
            previous_k=previous_k,
            k=self.k,
            qps=signals.qps,
            cv=cv,
            traffic=self.traffic,
        )
        return self.k


def make_scheduler():
    """Pass the returned class as scheduler_cls with method='eagle3'."""
    from vllm.v1.core.sched.scheduler import Scheduler

    class QPSScheduler(Scheduler):
        draft_length_controller_cls = QPSController

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.vllm_config.speculative_config.method != "eagle3":
                raise ValueError("QPS policy is calibrated only for EAGLE-3")

    return QPSScheduler
