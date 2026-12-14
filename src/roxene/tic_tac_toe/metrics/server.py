import logging
import threading
from typing import Protocol

from prometheus_client import start_http_server

from .registry import POOL_SIZE, TRIALS_RUNNING, TRIALS_TOTAL

logger = logging.getLogger(__name__)


class EnvironmentLike(Protocol):
    """The part of tic_tac_toe.Environment the gauge refresher calls."""

    def count_organisms(self) -> int: ...

    def count_trials(self, started: bool | None = None, completed: bool | None = None) -> int: ...


class MetricsServer:
    """Runs the /metrics HTTP server plus a gauge refresher in daemon threads."""

    def __init__(self, port: int, env: EnvironmentLike | None = None, refresh_seconds: float = 15.0):
        self._env = env
        self._refresh_seconds = refresh_seconds
        self._stop = threading.Event()
        # Bind 0.0.0.0 so the endpoint is reachable from other pods, not just localhost.
        start_http_server(port, addr="0.0.0.0")
        if env is not None:
            threading.Thread(target=self._refresh_loop, args=(env,), name="roxene-metrics-refresher", daemon=True).start()
        logger.info(f"Metrics endpoint listening on :{port}")

    def _refresh_loop(self, env: EnvironmentLike) -> None:
        while not self._stop.is_set():
            try:
                POOL_SIZE.set(env.count_organisms())
                TRIALS_RUNNING.set(env.count_trials(started=True, completed=False))
                TRIALS_TOTAL.set(env.count_trials())
            except Exception:
                logger.exception("Failed to refresh metric gauges")
            self._stop.wait(self._refresh_seconds)

    def stop(self) -> None:
        self._stop.set()


def start_server(port: int | None, env: EnvironmentLike | None = None) -> MetricsServer | None:
    """Start the metrics server if ``port`` is set and non-zero, else no-op."""
    if not port:
        return None
    return MetricsServer(int(port), env)
