import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

from ..outcome import Outcome


# --- Counters ---
TRIALS_COMPLETED = Counter("roxene_trials_completed", "Trials finished by this process.")
MOVES = Counter("roxene_moves", "Total moves played by this process.")
OUTCOMES = Counter("roxene_outcomes", "Moves tallied by outcome (VALID_MOVE/INVALID_MOVE/TIMEOUT).", ["outcome"])
# Labeled children of OUTCOMES, resolved once at startup.
VALID_MOVES = OUTCOMES.labels(outcome="VALID_MOVE")
INVALID_MOVES = OUTCOMES.labels(outcome="INVALID_MOVE")
TIMEOUTS = OUTCOMES.labels(outcome="TIMEOUT")
ORGANISMS_BRED = Counter("roxene_organisms_bred", "Organisms bred by this process.")
ORGANISMS_CULLED = Counter("roxene_organisms_culled", "Organisms culled by this process.")

# --- Per-trial timing (see TrialTimer below) ---
TRIAL_LOAD_TIME = Histogram("roxene_trial_load_seconds", "Time spent loading a trial's organisms (and whatever else it needs) before it runs.", buckets=(0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120))
TRIAL_RUN_TIME = Histogram("roxene_trial_duration_seconds", "Wall-clock time to run a single trial.", buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60))
TRIAL_SAVE_TIME = Histogram("roxene_trial_save_seconds", "Time spent saving the finished trial to the database.", buckets=(0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120))
TRIAL_WALL_TIME = Histogram("roxene_trial_wall_seconds", "Wall-clock time for one whole trial: load, run, and save.", buckets=(0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300))

# --- Player sync timing ---
PLAYER_SYNC_TIME = Histogram("roxene_player_sync_seconds", "Wall-clock time of one Player.sync() (the INPUT_READY/OUTPUT_READY handshake each move runs).", buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))

# --- Husbandry timing (see HusbandryTimer below) ---
HUSBANDRY_WALL = Histogram("roxene_husbandry_wall_seconds", "Wall-clock time of one whole between-trials husbandry step: the cull plus every breed attempt.", buckets=(0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300))
HUSBANDRY_CULL_TIME = Histogram("roxene_husbandry_cull_seconds", "Wall-clock time of the cull phase of one between-trials husbandry step (the env.cull() call).", buckets=(0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120))
HUSBANDRY_BREED_TIME = Histogram("roxene_husbandry_breed_seconds", "Total wall-clock time of the breed phase of one between-trials husbandry step (all env.breed() attempts, including retried skips).", buckets=(0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120))

# --- DB-backed gauges, refreshed on a timer (see MetricsServer) ---
POOL_SIZE = Gauge("roxene_pool_size", "Living organisms currently in the pool.")
TRIALS_RUNNING = Gauge("roxene_trials_running", "Trials currently in flight (started but not finished).")
TRIALS_TOTAL = Gauge("roxene_trials_total", "Total trials recorded so far.")

# --- Recording helpers: update the metrics above inline as work happens ---


def record_trial_outcomes(trial) -> None:
    """
    Record one finished trial's moves and outcomes.
    """
    TRIALS_COMPLETED.inc()
    for move in trial.moves:
        for outcome in move.outcomes:
            match outcome:
                case Outcome.VALID_MOVE:
                    VALID_MOVES.inc()
                case Outcome.INVALID_MOVE:
                    INVALID_MOVES.inc()
                case Outcome.TIMEOUT:
                    TIMEOUTS.inc()
    MOVES.inc(len(trial.moves))


def record_breed() -> None:
    ORGANISMS_BRED.inc()


def record_cull() -> None:
    ORGANISMS_CULLED.inc()


def record_trial_timings(timer) -> None:
    """Record one finished game's wall, load, run (duration), and save times into the histograms."""
    TRIAL_LOAD_TIME.observe(timer.load_seconds)
    TRIAL_RUN_TIME.observe(timer.run_seconds)
    TRIAL_SAVE_TIME.observe(timer.save_seconds)
    TRIAL_WALL_TIME.observe(timer.wall_seconds)


def record_player_sync_time(seconds: float) -> None:
    """One Player.sync() finished (timed-out attempts included)."""
    PLAYER_SYNC_TIME.observe(seconds)


def record_husbandry_timings(timer) -> None:
    """Record one husbandry step's wall, cull, and breed times; phases that never ran are skipped."""
    HUSBANDRY_WALL.observe(timer.wall_seconds)
    if timer.cull_seconds:
        HUSBANDRY_CULL_TIME.observe(timer.cull_seconds)
    if timer.breed_seconds:
        HUSBANDRY_BREED_TIME.observe(timer.breed_seconds)


# --- Timing context managers (the timers that feed the record_* helpers) ---


class _PhaseTimer:
    """Base for the per-step timers: a wall time plus named, re-accumulating phases."""

    def __init__(self) -> None:
        self.wall_seconds = 0.0

    @contextmanager
    def _phase(self, attribute: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            setattr(self, attribute, getattr(self, attribute) + time.perf_counter() - start)


class TrialTimer(_PhaseTimer):
    """Wall time for one game, split into its load, run, and save phases."""

    def __init__(self) -> None:
        super().__init__()
        self.load_seconds = 0.0
        self.run_seconds = 0.0
        self.save_seconds = 0.0

    @contextmanager
    def loading(self):
        with self._phase("load_seconds"):
            yield

    @contextmanager
    def running(self):
        with self._phase("run_seconds"):
            yield

    @contextmanager
    def saving(self):
        with self._phase("save_seconds"):
            yield


class HusbandryTimer(_PhaseTimer):
    """Time of one between-trials husbandry step, split into its cull and breed phases."""

    def __init__(self) -> None:
        super().__init__()
        self.cull_seconds = 0.0
        self.breed_seconds = 0.0

    @contextmanager
    def culling(self):
        with self._phase("cull_seconds"):
            yield

    @contextmanager
    def breeding(self):
        with self._phase("breed_seconds"):
            yield


@contextmanager
def _timer(timer, record_timings):
    """Time a timer's wall; on exit record its phase times into the histograms."""
    start = time.perf_counter()
    try:
        yield timer
    finally:
        timer.wall_seconds = time.perf_counter() - start
        record_timings(timer)


@contextmanager
def trial_timer():
    """Track one game; on exit records its wall, load, run, and save times into the histograms."""
    timer = TrialTimer()
    with _timer(timer, record_trial_timings):
        yield timer


@contextmanager
def husbandry_timer():
    """Track one husbandry step; records its cull and breed times into the histograms on exit."""
    timer = HusbandryTimer()
    with _timer(timer, record_husbandry_timings):
        yield timer


@contextmanager
def player_sync_timer():
    """Time one Player.sync() handshake; records it into the histogram on exit."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record_player_sync_time(time.perf_counter() - start)
