"""Provisional Qwen3-8B/EAGLE-3 H100 policy from the published QPS sweep.

Requires the sibling vLLM checkout's ControllerSignals scheduler hook.
Acceptance is an evidence gate only: the sweep published no acceptance cutoffs.
"""

import math

from qps_calibration import load_results


class QPSController:
    """Choose draft length from traffic and available verification evidence.

    Request rate and interarrival CV select a measured throughput row.
    Recent draft acceptance gates the decision, and persistence and dwell time
    keep the draft length stable as traffic fluctuates.
    """

    def __init__(
        self,
        *,
        gain_margin=0.005,  # Fractional throughput gain a switch must exceed.
        min_drafts=32,      # Minimum number of recently verified draft tokens.
        consecutive=3,      # Consecutive decisions that must recommend the same K.
        dwell_seconds=1.0,  # Minimum seconds in the current state before switching.
        burst_enter=1.5,    # Interarrival CV at or above which traffic becomes bursty.
        burst_exit=0.75,    # Interarrival CV at or below which traffic becomes steady.
        results_path=None,  # Optional path to a custom calibration table in Markdown.
    ):
        if not math.isfinite(gain_margin) or gain_margin < 0:
            raise ValueError("gain_margin must be finite and nonnegative")
        if any(type(n) is not int or n < 1 for n in (min_drafts, consecutive)):
            raise ValueError("Counts must be positive integers")
        if not math.isfinite(dwell_seconds) or dwell_seconds < 0:
            raise ValueError("dwell_seconds must be finite and nonnegative")
        if not 0 <= burst_exit < burst_enter < math.inf:
            raise ValueError("Invalid burst hysteresis")
        self.tables = load_results(results_path)
        self.gain_margin = gain_margin
        self.min_drafts = min_drafts
        self.consecutive = consecutive
        self.dwell_seconds = dwell_seconds
        self.burst_enter, self.burst_exit = burst_enter, burst_exit
        self.k = 1
        self.traffic = "steady"
        self.entered_at = None
        self.pending_switch: tuple[int, int] | None = None

    def forward(self, signals):
        if signals.max_k < 3:
            raise ValueError("The measured policy requires max_k >= 3")
        if self.entered_at is None:
            self.entered_at = signals.now

        cv = signals.arrival_cv
        traffic = self.traffic
        if cv is not None:
            if cv >= self.burst_enter:
                traffic = "bursty"
            elif cv <= self.burst_exit:
                traffic = "steady"
        if traffic != self.traffic:
            self.traffic = traffic
            self.pending_switch = None

        candidate_k = self._candidate_k(signals)
        if candidate_k == self.k:
            self.pending_switch = None
            return self.k

        pending_k, votes = self.pending_switch or (self.k, 0)
        votes = votes + 1 if pending_k == candidate_k else 1
        if (
            votes >= self.consecutive
            and signals.now - self.entered_at >= self.dwell_seconds
        ):
            self.k = candidate_k
            self.entered_at = signals.now
            self.pending_switch = None
        else:
            self.pending_switch = (candidate_k, votes)
        return self.k

    def _candidate_k(self, signals):
        """Return the best measured K when traffic and evidence support a switch."""
        table = self.tables[self.traffic]
        if signals.arrival_cv is None or not min(table) <= signals.qps <= max(table):
            return self.k
        if (
            sum(signals.drafted_by_position) < self.min_drafts
            or signals.acceptance is None
        ):
            return self.k

        nearest_qps = min(table, key=lambda qps: (abs(qps - signals.qps), qps))
        rates = table[nearest_qps]
        best_k = max(range(1, 4), key=lambda k: rates[k - 1])
        if rates[best_k - 1] > rates[self.k - 1] * (1 + self.gain_margin):
            return best_k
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
