import time
import unittest

from prometheus_client import REGISTRY

from roxene.tic_tac_toe import Player, Trial, metrics


def sample(name: str, labels: dict[str, str] | None = None) -> float:
    """A sample's value by name and exact label set; labels=None matches only the unlabelled sample."""
    want = labels or {}
    for family in REGISTRY.collect():
        for s in family.samples:
            if s.name == name and s.labels == want:
                return s.value
    raise AssertionError(f"no sample named {name!r} with labels {want!r}")


class TrialTiming_test(unittest.TestCase):

    def test_trial_timer_phases_and_histograms(self):
        names = ("roxene_trial_wall_seconds", "roxene_trial_load_seconds", "roxene_trial_save_seconds")
        before = {name: sample(f"{name}_count") for name in names}
        with metrics.trial_timer() as timer:
            with timer.loading():
                time.sleep(0.005)
            with timer.running():
                time.sleep(0.005)
            with timer.saving():
                time.sleep(0.005)
        self.assertGreater(timer.load_seconds, 0.004)
        self.assertGreater(timer.run_seconds, 0.004)
        self.assertGreater(timer.save_seconds, 0.004)
        self.assertGreaterEqual(timer.wall_seconds, timer.load_seconds + timer.run_seconds + timer.save_seconds)
        for name in names:
            self.assertEqual(sample(f"{name}_count") - before[name], 1)
            self.assertGreater(sample(f"{name}_sum"), 0.0)

    def test_record_player_sync(self):
        before = sample("roxene_player_sync_seconds_count")
        metrics.record_player_sync_time(0.001)
        self.assertEqual(sample("roxene_player_sync_seconds_count") - before, 1)
        self.assertGreaterEqual(sample("roxene_player_sync_seconds_sum"), 0.001)

    def test_husbandry_timer_phases_and_histograms(self):
        names = ("roxene_husbandry_cull_seconds", "roxene_husbandry_breed_seconds", "roxene_husbandry_wall_seconds")
        before = {name: sample(f"{name}_count") for name in names}
        with metrics.husbandry_timer() as timer:
            with timer.culling():
                time.sleep(0.001)
            with timer.breeding():
                time.sleep(0.001)
            with timer.breeding():  # a retried (skipped) attempt is timed too
                time.sleep(0.001)
        self.assertGreaterEqual(timer.cull_seconds, 0.001)
        self.assertGreaterEqual(timer.breed_seconds, 0.002)
        self.assertGreaterEqual(timer.wall_seconds, timer.cull_seconds + timer.breed_seconds)
        for name in names:
            self.assertEqual(sample(f"{name}_count") - before[name], 1)
            self.assertGreater(sample(f"{name}_sum"), 0.0)

    def test_husbandry_skipped_breed_not_recorded(self):
        breed_before = sample("roxene_husbandry_breed_seconds_count")
        with metrics.husbandry_timer() as timer:
            with timer.culling():
                time.sleep(0.001)
        self.assertEqual(timer.breed_seconds, 0.0)
        self.assertEqual(sample("roxene_husbandry_breed_seconds_count") - breed_before, 0)

    def test_record_trial(self):
        trial_before = sample("roxene_trials_completed_total")
        moves_before = sample("roxene_moves_total")
        valid_before = sample("roxene_outcomes_total", {"outcome": "VALID_MOVE"})
        invalid_before = sample("roxene_outcomes_total", {"outcome": "INVALID_MOVE"})
        timeout_before = sample("roxene_outcomes_total", {"outcome": "TIMEOUT"})
        trial = Trial(Player(), Player())
        trial.run(queued_input=[(1, 1), (0, 1), (0, 0), (1, 0), (2, 2)])
        metrics.record_trial_outcomes(trial)
        self.assertEqual(sample("roxene_trials_completed_total") - trial_before, 1)
        self.assertEqual(sample("roxene_moves_total") - moves_before, len(trial.moves))
        # this queued game is all-valid: every move tallies as VALID_MOVE, none invalid or timeout
        self.assertEqual(sample("roxene_outcomes_total", {"outcome": "VALID_MOVE"}) - valid_before, len(trial.moves))
        self.assertEqual(sample("roxene_outcomes_total", {"outcome": "INVALID_MOVE"}) - invalid_before, 0)
        self.assertEqual(sample("roxene_outcomes_total", {"outcome": "TIMEOUT"}) - timeout_before, 0)

    def test_trial_timings_recorded_on_error(self):
        wall_before = sample("roxene_trial_wall_seconds_count")
        with self.assertRaises(RuntimeError):
            with metrics.trial_timer() as timer:
                with timer.loading():
                    time.sleep(0.001)
                raise RuntimeError("boom")
        self.assertEqual(sample("roxene_trial_wall_seconds_count") - wall_before, 1)

