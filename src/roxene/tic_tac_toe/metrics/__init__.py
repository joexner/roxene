"""Prometheus metrics for roxene workers.

Opt-in: nothing starts until :func:`start_server` is called with a non-zero port."""
from .registry import (
    HUSBANDRY_BREED_TIME,
    HUSBANDRY_CULL_TIME,
    HUSBANDRY_WALL,
    MOVES,
    ORGANISMS_BRED,
    ORGANISMS_CULLED,
    OUTCOMES,
    PLAYER_SYNC_TIME,
    POOL_SIZE,
    TRIAL_RUN_TIME,
    TRIAL_LOAD_TIME,
    TRIAL_SAVE_TIME,
    TRIAL_WALL_TIME,
    TRIALS_COMPLETED,
    TRIALS_RUNNING,
    TRIALS_TOTAL,
    HusbandryTimer,
    TrialTimer,
    husbandry_timer,
    player_sync_timer,
    record_breed,
    record_cull,
    record_husbandry_timings,
    record_player_sync_time,
    record_trial_outcomes,
    record_trial_timings,
    trial_timer,
)
from .server import MetricsServer, start_server
