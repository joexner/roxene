import logging
import uuid
from datetime import datetime
from typing import Set, List

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.sql.expression import func

from .move import Move
from .outcome import Outcome
from .players import REQUIRED_INPUTS, REQUIRED_OUTPUTS, Player
from .population import Population
from .trial import Trial
from ..gene import Gene
from ..genes.composite_gene import CompositeGene
from ..genes.connect_neurons import ConnectNeurons
from ..genes.create_neuron import CreateNeuron
from ..genes.rotate_cells import RotateCells
from ..mutagen import Mutagen
from ..mutagens.wiggle_create_neuron import WiggleCreateNeuron, CNLayer
from ..organism import Organism
from ..util import random_neuron_state
from ..util import wiggle, get_rng

logger = logging.getLogger(__name__)

class Environment(object):
    """
    Represents the environment in which organisms interact, evolve, and compete.

    This class manages the population of organisms, their mutations, trials, and evolutionary processes.
    It also handles interactions with the database and random number generation for reproducibility.

    Attributes:
        population (Population): The population of organisms in the environment.
        mutagens (List[Mutagen]): A list of mutagens used to modify genotypes.
        sessionmaker (sessionmaker): The SQLAlchemy ORM sessionmaker for database interactions.
    """

    population: Population
    sessionmaker: sessionmaker

    def __init__(self, engine: Engine):
        self.population = Population()
        self.sessionmaker = sessionmaker(engine)

    def populate(self, num_organisms: int, neuron_shape = None):
        if neuron_shape is None:
            neuron_shape = {"input_size": 10, "feedback_size": 5, "hidden_size": 10}
        batch_size = 100
        for batch_start in range(0, num_organisms, batch_size):
            batch_end = min(batch_start + batch_size, num_organisms)
            with self.sessionmaker.begin() as session:
                for i in range(batch_start, batch_end):
                    # Build the genotype
                    # For each required output, make an output neuron, wire it to all the inputs and rotate it to the back
                    child_genes = list()
                    for _ in REQUIRED_OUTPUTS:
                        child_genes.extend([
                            CreateNeuron(**random_neuron_state(**neuron_shape)),
                            *[ConnectNeurons(n, n) for n in range(1, len(REQUIRED_INPUTS) + 1)],
                            RotateCells()
                        ])
                    base_genotype = CompositeGene(child_genes)

                    # Create the organism and add it to the population
                    new_organism: Organism = Organism(REQUIRED_INPUTS, REQUIRED_OUTPUTS, base_genotype)
                    self.population.add(new_organism, session)

                    if (i + 1) % 10 == 0:
                        logger.info(f"Populated {i + 1}/{num_organisms} organisms")

            logger.info(f"Committed batch {batch_start + 1}–{batch_end}")

        logger.info(f"Populated {num_organisms} organisms total")

    def count_organisms(self) -> int:
        with self.sessionmaker() as session:
            return self.population.count(session)

    def count_trials(self, started: bool = None, completed: bool = None) -> int:
        select_statement = select(func.count(Trial.id))
        if started is not None:
            if started:
                select_statement = select_statement.where(Trial.start_date.isnot(None))
            else:
                select_statement = select_statement.where(Trial.start_date.is_(None))
        if completed is not None:
            if completed:
                select_statement = select_statement.where(Trial.end_date.isnot(None))
            else:
                select_statement = select_statement.where(Trial.end_date.is_(None))
        with self.sessionmaker() as session:
            return session.scalar(select_statement)

    def add_mutagens(self, num_mutagens):
        mutagen_severity_spread_log_wiggle = 0.03
        for n in range(num_mutagens):
            with self.sessionmaker.begin() as session:
                layer = get_rng().choice(CNLayer)
                base_susceptibility: float = min(wiggle(0.001, mutagen_severity_spread_log_wiggle), 1.0)
                severity = get_rng().random()
                new_mutagen = WiggleCreateNeuron(layer, severity, base_susceptibility)
                session.add(new_mutagen)

    def add_mutagen(self, new_mutagen: Mutagen):
        with self.sessionmaker.begin() as session:
            session.add(new_mutagen)

    def get_mutagens(self, session: Session):
        return session.scalars(select(Mutagen)).all()

    def start_trial(self) -> Trial:
        with (self.sessionmaker(expire_on_commit=False) as session):

            logger.debug("Selecting organisms for trial")
            org_ids: List[uuid.UUID] = self.population.sample(2, True, session)
            logger.debug(f"Claimed organisms {org_ids}")

            logger.debug("Building players from organisms")
            # Bind by ID, so nothing is loaded before the trial is written out
            players = [Player(organism_id=organism_id) for organism_id in org_ids]

            logger.debug("Building trial from players")
            trial = Trial(*players)
            trial.start_date = datetime.now()
            session.add(trial)

            # Commit before the slow part, so other workers see these organisms as busy
            session.commit()
            logger.debug(f"Saved trial {trial.id}")

            logger.debug("Loading organisms for trial")
            # Bulk-load so the selectin collections batch across both organisms
            organisms = session.scalars(
                select(Organism).where(Organism.id.in_(org_ids))
            ).unique().all()
            organism_by_id = {organism.id: organism for organism in organisms}
            for player in players:
                # Load the organisms so the trial can be played after this session is gone
                player.organism = organism_by_id[player.organism_id]

            logger.debug("Done starting trial")
            return trial

    def complete_trial(self, trial: Trial):
        with self.sessionmaker(expire_on_commit=False) as session:
            trial.end_date = datetime.now()
            session.add(trial)
            session.commit()

    def cull(self, num_to_compare: int = 10) -> bool:
        with self.sessionmaker.begin() as session:
            selectee_ids = self.population.sample(num_to_compare, True, session)
            selectee_scores: dict[uuid.UUID, int] = dict([(oid, 0) for oid in selectee_ids])
            relevant_moves = self.get_relevant_moves(selectee_ids, session)
            num_moves = 0
            for move in relevant_moves:
                selectee_scores[move.organism_id] += self.score_move(move)
                num_moves += 1

            logger.info(f"Found {num_moves} relevant moves to cull about")

            if num_moves == 0:
                return False

            # Put the least-fit Organisms at the front of the list
            sorted_orgs_and_scores = sorted(selectee_scores.items(), key=lambda item: item[1])

            # selectee_scores is keyed by organism id, so duplicate picks collapse and
            # the list can be shorter than num_to_compare. Index against the real length.
            num_selectees = len(sorted_orgs_and_scores)
            if num_selectees == 0:
                return False

            index_to_kill = int((get_rng().random() ** 2) * num_selectees)  # Squaring the random number to skew it towards the lower end
            logger.info(f"Removing organism at index {index_to_kill} of {num_selectees}")

            organism_id_to_kill = sorted_orgs_and_scores[index_to_kill][0]
            self.population.remove(organism_id_to_kill, session)

            logger.info(f"Culled organism {organism_id_to_kill}")
            return True

    def breed(self, num_to_compare: int = 10):
        with self.sessionmaker.begin() as session:
            selectee_ids = self.population.sample(num_to_compare, False, session)
            selectee_scores: dict[uuid.UUID, int] = dict([(oid, 0) for oid in selectee_ids])
            relevant_moves = self.get_relevant_moves(selectee_ids, session)
            num_moves = 0
            for move in relevant_moves:
                selectee_scores[move.organism_id] += self.score_move(move)
                num_moves += 1

            logger.info(f"Found {num_moves} relevant moves to breed about")

            if num_moves == 0:
                return False

            # Put the fittest Organisms at the front of the list
            sorted_orgs_and_scores = sorted(selectee_scores.items(), key=lambda item: item[1], reverse=True)

            # Squaring the random number skews it towards the front,
            # but don't just take the very fittest always
            #TODO: Examine / parameterize this
            num_selectees = len(sorted_orgs_and_scores)
            if num_selectees == 0:
                return False

            index_to_clone = int((get_rng().random() ** 2) * num_selectees)
            logger.info(f"Cloning organism at index {index_to_clone} of {num_selectees}")

            organism_id_to_breed = sorted_orgs_and_scores[index_to_clone][0]
            # One scope per breed: mutate() lazy-loads child_genes and stages INSERTs
            # which would otherwise autoflush mid-walk
            with session.no_autoflush:
                new_organism = self.clone(organism_id_to_breed, session)
                self.population.add(new_organism, session)

            logger.info(f"Bred organism {new_organism.id} from {organism_id_to_breed}")
            return True

    def clone(self, organism_id: uuid.UUID, session: Session, mutate=True) -> Organism:
        original_genotype = session.scalar(select(Gene)
                             .join_from(Organism, Gene)
                             .where(Organism.id == organism_id))
        clone_genotype = original_genotype
        if mutate:
            for mutagen in self.get_mutagens(session):
                clone_genotype = mutagen.mutate(clone_genotype, session)
        return Organism(REQUIRED_INPUTS, REQUIRED_OUTPUTS, clone_genotype)

    def score_move(self, move):
        score = 0
        for outcome in move.outcomes:  # Zero-sum is insufficiently motivational
            if outcome is Outcome.WIN:          score += 100
            if outcome is Outcome.TIE:          score += 10
            if outcome is Outcome.VALID_MOVE:   score += 1
            if outcome is Outcome.LOSE:         score -= 10
            if outcome is Outcome.INVALID_MOVE: score -= 50
            if outcome is Outcome.TIMEOUT:      score -= 100
        return score

    def get_relevant_moves(self, selectee_ids: Set[str], session: Session):
        return session.scalars(
            select(Move)
            .join(Organism)
            .where(Organism.id.in_(selectee_ids)))