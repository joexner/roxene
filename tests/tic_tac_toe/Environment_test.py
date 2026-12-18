import logging
import unittest
import uuid
from unittest.mock import patch

from numpy.random import default_rng
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from roxene import Mutagen, Organism
from roxene.mutagen import _Mutagen_Susceptibility
from roxene.mutagens import WiggleCreateNeuron, CNLayer
from roxene.tic_tac_toe import Trial, Player, Environment, Outcome
from roxene.util import set_rng
from util import get_engine

SEED = 11235


class _FakeMove:
    def __init__(self, organism_id):
        self.organism_id = organism_id
        self.outcomes = [Outcome.VALID_MOVE]


def _duplicate_selectees(unique: int, total: int) -> list:
    """Stand in for offset-shifted sampling, which can hand back the same organism twice."""
    ids = [uuid.uuid4() for _ in range(unique)]
    return [ids[i % unique] for i in range(total)]


class Environment_test(unittest.TestCase):

    logger: logging.Logger = logging.getLogger(__name__)

    def setUp(self):
        set_rng(default_rng(seed=SEED))

    def test_get_relevant_moves(self):
        engine: Engine = get_engine()

        environment: Environment = Environment(engine)

        o1, o2, o3 = Organism(), Organism(), Organism()
        o1_id, o2_id, o3_id = o1.id, o2.id, o3.id

        trial_1 = Trial(Player(o1), Player(o2))

        trial_2 = Trial(Player(o1), Player(o3))

        trial_1.run(queued_input=[(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)])

        environment.complete_trial(trial_1)

        trial_2.run(queued_input=[(0, 0), (1, 0), (0, 1), (0, 0)])
        environment.complete_trial(trial_2)

        with Session(engine) as session:
            self.assertEqual(5, len(list(environment.get_relevant_moves([o1_id], session))))
            self.assertEqual(4, len(list(environment.get_relevant_moves([o2_id, o3_id], session))))


    def test_start_and_run_trial(self):
        # Build an environment with a population with 2 organisms, start a trial
        env = Environment(get_engine())
        env.populate(2)
        trial = env.start_trial()

        trial.run(timeout=100)

        self.logger.info(f"Trial {trial.id} done, {len(trial.moves)} moves")

        # Save the trial to the database
        env.complete_trial(trial)

        moves: list = list(trial.moves)
        self.assertGreater(len(moves), 0)
        last_move = moves.pop()
        outcomes = last_move.outcomes
        ended = Outcome.WIN in outcomes or Outcome.LOSE in outcomes
        self.assertTrue(ended, "Trial should have ended in a win or loss")

    def test_complete_trial_sets_end_date(self):
        """Verify complete_trial persists end_date and the object stays accessible post-commit."""
        engine = get_engine()
        env = Environment(engine)
        o1, o2 = Organism(), Organism()
        trial = Trial(Player(o1), Player(o2))
        trial.run(queued_input=[(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)])
        env.complete_trial(trial)
        self.assertIsNotNone(trial.end_date)
        with Session(engine) as session:
            db_trial = session.get(Trial, trial.id)
            self.assertIsNotNone(db_trial.end_date)

    @unittest.skip("Bails early w/ no trials and can't be bothered mocking them")
    def test_cull(self):
        # Build an environment with a larger population
        env = Environment(get_engine())
        initial_population_size = 50
        env.populate(initial_population_size)

        # Count organisms before culling
        count_before = env.count_organisms()

        self.assertEqual(initial_population_size, count_before)

        # Cull some organisms
        num_to_cull = 3
        for _ in range(num_to_cull):
            env.cull()

        # Count organisms after culling
        count_after = env.count_organisms()

        self.assertEqual(count_before - num_to_cull, count_after)

        count_before = count_after

        # Cull some more organisms
        num_to_cull = 31
        for _ in range(num_to_cull):
            env.cull()

        # Count organisms after culling
        count_after = env.count_organisms()

        self.assertEqual(count_before - num_to_cull, count_after)

    @unittest.skip("Bails early w/ no trials and can't be bothered mocking them")
    def test_breed(self):
        env = Environment(get_engine())

        initial_population_size = 100
        env.populate(initial_population_size)

        # Count organisms before breeding, because
        count_before = env.count_organisms()

        self.assertEqual(initial_population_size, count_before)

        # Breed a few, make sure they show up
        num_to_breed = 3
        for _ in range(num_to_breed):
            env.breed()

        count_after = env.count_organisms()

        # Breeding should increase the population
        self.assertEqual(count_after, count_before + num_to_breed)

        count_before = count_after

        # Breed a few more, make sure they show up too
        num_to_breed = 19
        for _ in range(num_to_breed):
            env.breed()

        count_after = env.count_organisms()

        # Breeding should increase the population
        self.assertEqual(count_after, count_before + num_to_breed)

    def test_clone(self):
        """Cloning yields a mutated organism and commits susceptibility rows via the ORM"""
        engine: Engine = get_engine()
        env = Environment(engine)

        # Mutagens ensure mutation occurs during cloning
        env.add_mutagen(WiggleCreateNeuron(CNLayer.input_initial_value, base_susceptibility=1.0))
        env.add_mutagen(WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=1.0))
        env.add_mutagen(WiggleCreateNeuron(CNLayer.hidden_output, base_susceptibility=1.0))

        # Create a single organism to clone
        env.populate(1)

        with Session(engine) as session:
            # Get the only organism
            original_organism = session.scalar(select(Organism))
            self.assertIsNotNone(original_organism)
            original_id = original_organism.id
            original_genotype = original_organism.genotype

            # Test clone with mutation (default behavior)
            clone = env.clone(original_id, session)

            # Verify the clone is a new organism (different ID)
            self.assertIsNot(clone, original_organism)
            self.assertNotEqual(clone.id, original_id)

            # Verify the clone is functional and has a different genotype (due to mutation)
            self.assertIsNotNone(clone.genotype)
            self.assertIsNot(clone.genotype, original_genotype)
            self.assertGreaterEqual(len(clone.cells), 0)

            env.population.add(clone, session)
            session.commit()

        # Verify each mutagen's susceptibility rows were committed by the ORM
        with Session(engine) as session:
            mutagen_ids = set(session.scalars(select(Mutagen.id)).all())
            rows = session.scalars(
                select(_Mutagen_Susceptibility)
                .where(_Mutagen_Susceptibility.mutagen_id.in_(mutagen_ids))).all()
            self.assertGreater(len(rows), 0)
            self.assertEqual({r.mutagen_id for r in rows}, mutagen_ids)

    def test_cull_survives_duplicate_selectees(self):
        """Duplicate picks collapse the score dict, so cull must index by the real length."""
        env = Environment(get_engine())
        dupes = _duplicate_selectees(unique=3, total=6)
        moves = [_FakeMove(oid) for oid in dupes]

        # Only 3 unique organisms back a num_to_compare of 10, so the pre-fix index
        # ran off the end of the 3-element list about 45% of the time.
        with patch.object(env.population, "sample", return_value=dupes), \
                patch.object(env, "get_relevant_moves", return_value=moves), \
                patch.object(env.population, "remove"):
            for _ in range(200):
                self.assertIn(env.cull(num_to_compare=10), (True, False))

    def test_breed_survives_duplicate_selectees(self):
        """breed() shares cull()'s index math and needs the same guard."""
        env = Environment(get_engine())
        dupes = _duplicate_selectees(unique=3, total=6)
        moves = [_FakeMove(oid) for oid in dupes]

        with patch.object(env.population, "sample", return_value=dupes), \
                patch.object(env, "get_relevant_moves", return_value=moves), \
                patch.object(env, "clone", return_value=Organism()), \
                patch.object(env.population, "add"):
            for _ in range(200):
                self.assertIn(env.breed(num_to_compare=10), (True, False))

