from bisect import insort
from collections import deque
from dataclasses import dataclass
from math import isfinite
import time

from vllm.v1.core.sched.scheduler import Scheduler


@dataclass(frozen=True)
class ControllerSignals:
    now: float
    qps: float
    max_k: int
    drafted_by_position: tuple[int, ...] = ()
    accepted_by_position: tuple[int, ...] = ()
    arrival_cv: float | None = None

    @property
    def acceptance(self):
        drafted = sum(self.drafted_by_position)
        return sum(self.accepted_by_position) / drafted if drafted else None


class ArrivalHistory:
    def __init__(self, window_seconds=1.0):
        if not isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be positive and finite")
        self.window_seconds = window_seconds
        self.arrivals = deque()

    def record(self, now, *, arrived_at=None):
        arrived_at = now if arrived_at is None else arrived_at
        if not isfinite(now) or not isfinite(arrived_at) or arrived_at > now:
            raise ValueError("Arrival must be finite and no later than now")
        self.qps(now)
        if arrived_at <= now - self.window_seconds:
            return
        if not self.arrivals or arrived_at >= self.arrivals[-1]:
            self.arrivals.append(arrived_at)
        else:
            insort(self.arrivals, arrived_at)

    def qps(self, now):
        while self.arrivals and self.arrivals[0] <= now - self.window_seconds:
            self.arrivals.popleft()
        return len(self.arrivals) / self.window_seconds

    def interarrival_cv(self, now):
        self.qps(now)
        times = list(self.arrivals)
        gaps = [b - a for a, b in zip(times, times[1:])]
        if len(gaps) < 2:
            return None
        mean = sum(gaps) / len(gaps)
        if mean <= 0:
            return None
        return (sum((gap - mean) ** 2 for gap in gaps) / len(gaps)) ** 0.5 / mean


@dataclass(frozen=True)
class BatchMetadata:
    context_lengths: tuple[int, ...]
    max_k: int
    drafted_by_position: tuple[int, ...] = ()
    accepted_by_position: tuple[int, ...] = ()


class AcceptanceHistory:
    def __init__(self, max_k, window=16):
        self.max_k = max_k
        self.steps = deque(maxlen=window)
        self.clear()

    def clear(self):
        self.steps.clear()
        self.drafted = [0] * self.max_k
        self.accepted = [0] * self.max_k

    def record_step(self, outcomes):
        if not outcomes:
            return
        drafted = [0] * self.max_k
        accepted = [0] * self.max_k
        for proposed_count, accepted_count in outcomes:
            for index in range(proposed_count):
                drafted[index] += 1
            for index in range(accepted_count):
                accepted[index] += 1
        if len(self.steps) == self.steps.maxlen:
            old_drafted, old_accepted = self.steps.popleft()
            for index in range(self.max_k):
                self.drafted[index] -= old_drafted[index]
                self.accepted[index] -= old_accepted[index]
        for index in range(self.max_k):
            self.drafted[index] += drafted[index]
            self.accepted[index] += accepted[index]
        self.steps.append((drafted, accepted))

    def snapshot(self):
        return tuple(self.drafted), tuple(self.accepted)


original_init = Scheduler.__init__
original_schedule = Scheduler.schedule
original_add_request = Scheduler.add_request


def init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    self.draft_length_controller = None
    self.draft_acceptance_history = None
    self.draft_arrival_history = ArrivalHistory()
    self.previous_draft_k = self.num_spec_tokens
    controller_cls = getattr(self, "draft_length_controller_cls", None)
    if controller_cls is not None:
        if self.num_spec_tokens <= 0:
            raise ValueError("A draft length controller needs speculative decoding.")
        if self.parallel_config.data_parallel_size > 1:
            raise ValueError("Draft length controllers require data_parallel_size=1.")
        self.draft_length_controller = controller_cls()
        self.draft_acceptance_history = AcceptanceHistory(self.num_spec_tokens)


def schedule(self, *args, **kwargs):
    output = original_schedule(self, *args, **kwargs)
    if output.num_scheduled_tokens and self.draft_length_controller is not None:
        drafted, accepted = self.draft_acceptance_history.snapshot()
        now = time.monotonic()
        signals = ControllerSignals(
            now=now,
            qps=self.draft_arrival_history.qps(now),
            arrival_cv=self.draft_arrival_history.interarrival_cv(now),
            max_k=self.num_spec_tokens,
            drafted_by_position=drafted,
            accepted_by_position=accepted,
        )
        k = self.draft_length_controller.forward(signals)
        if type(k) is not int or not 0 <= k <= signals.max_k:
            raise ValueError(f"Controller must return an integer in [0, {signals.max_k}], got {k!r}")
        output.num_spec_tokens_to_schedule = k
        if self.previous_draft_k == 0 and k > 0:
            self.draft_acceptance_history.clear()
        self.previous_draft_k = k
    return output


def add_request(self, request):
    if self.draft_length_controller is not None and request.request_id not in self.requests:
        now = time.monotonic()
        arrival_age = max(0.0, time.time() - request.arrival_time)
        self.draft_arrival_history.record(now, arrived_at=now - arrival_age)
    return original_add_request(self, request)


Scheduler.__init__ = init
Scheduler.schedule = schedule
Scheduler.add_request = add_request


source_path = original_init.__globals__["__file__"]
print(f"Installing vLLM 0.32 scheduler compatibility in {source_path}", flush=True)
source = open(source_path).read()
replacements = [
    (
        "                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)\n",
        "                        (self.num_spec_tokens > 0\n"
        "                         and self.dynamic_sd_lookup is None\n"
        "                         and self.draft_length_controller is None)\n",
        "                         and self.draft_length_controller is None)\n",
    ),
    (
        "        spec_decoding_stats: SpecDecodingStats | None = None\n",
        "        spec_decoding_stats: SpecDecodingStats | None = None\n"
        "        draft_outcomes: list[tuple[int, int]] = []  # adapter: A100 QPS validation\n",
        "        spec_decoding_stats: SpecDecodingStats | None = None\n"
        "        draft_outcomes: list[tuple[int, int]] = []  # adapter: A100 QPS validation\n",
    ),
    (
    "                spec_decoding_stats = self.make_spec_decoding_stats(\n",
    "                if not output_is_stale:\n"
    "                    invalid = scheduler_output.num_invalid_spec_tokens or {}\n"
    "                    valid_drafts = num_draft_tokens - invalid.get(req_id, 0)\n"
    "                    if valid_drafts > 0:\n"
    "                        draft_outcomes.append(\n"
    "                            (valid_drafts, min(num_accepted, valid_drafts))\n"
    "                        )\n"
    "                spec_decoding_stats = self.make_spec_decoding_stats(\n",
    "                    valid_drafts = num_draft_tokens - invalid.get(req_id, 0)\n",
    ),
    (
        "        # Remove the stopped requests from the running and waiting queues.\n",
        "        if self.draft_acceptance_history is not None and num_scheduled_tokens:\n"
        "            self.draft_acceptance_history.record_step(draft_outcomes)\n\n"
        "        # Remove the stopped requests from the running and waiting queues.\n",
        "            self.draft_acceptance_history.record_step(draft_outcomes)\n",
    ),
]
for old, new, installed in replacements:
    count = source.count(old)
    already_installed = source.count(new)
    print(
        f"Scheduler hook match count: {count}; installed: {already_installed}: {old!r}",
        flush=True,
    )
    if already_installed == 1:
        continue
    if count != 1 or already_installed:
        raise RuntimeError(f"vLLM 0.32 scheduler hook did not match exactly once: {old!r}")
    source = source.replace(old, new, 1)
with open(source_path, "w") as stream:
    stream.write(source)
print("vLLM 0.32 scheduler compatibility installed", flush=True)
