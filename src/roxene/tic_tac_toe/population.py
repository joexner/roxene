import logging
import time
import uuid
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import func

from .players import Player
from .trial import Trial
from ..organism import Organism
from ..util import get_rng

logger = logging.getLogger(__name__)

class Population:

    def add(self, organism: Organism, session: Session):
        session.add(organism)

    def remove(self, organism_id_to_kill: uuid.UUID, session: Session):
        existing = session.execute(
            select(Organism.deleted_date).where(Organism.id == organism_id_to_kill)).first()
        if existing is None:
            raise ValueError(f"No organism with ID {organism_id_to_kill} found to delete.")
        if existing[0] is not None:
            raise ValueError(f"Organism {organism_id_to_kill} is already removed.")
        session.execute(update(Organism).where(Organism.id == organism_id_to_kill)
                        .values(deleted_date=datetime.now()))

    def count(self, session: Session) -> int:
        """Count the total number of living organisms in the population."""
        return session.scalar(select(func.count(Organism.id)).where(Organism.deleted_date.is_(None)))

    def sample(self, num_to_select: int, idle_only: bool, session: Session):

        # Build the base stmt once
        candidate_select_stmt = select(Organism.id).where(Organism.deleted_date.is_(None)).order_by(Organism.id)
        if idle_only:
            busy_organisms_query = (select(Organism.id)
                                    .join(Player)
                                    .join(Trial)
                                    .where(Trial.end_date.is_(None)))
            candidate_select_stmt = candidate_select_stmt.where(~Organism.id.in_(busy_organisms_query))

        if logger.isEnabledFor(logging.DEBUG):
            start = time.perf_counter()
        num_candidates = session.execute(select(func.count()).select_from(candidate_select_stmt.subquery())).scalar()
        if logger.isEnabledFor(logging.DEBUG):
            end = time.perf_counter()
            logger.debug(f"Count query took {end - start} seconds")

        if num_candidates < num_to_select:
            raise ValueError(f"Only {num_candidates} candidates available, not enough candidates to select {num_to_select} organisms. ")

        # Two-phase claim. Phase 1 draws candidates with a plain (lock-free) SELECT at a
        # random offset; phase 2 locks exactly those candidates by ID. Never combine
        # OFFSET with FOR UPDATE: the lock is applied to every row the scan passes
        # through, not just the returned one, and those locks are held until commit.
        # With a random offset that locked ~half the table per call, and the retry
        # loop held the locks across attempts, so every empty retry poisoned the
        # candidate pool for all concurrent workers (claim storm, ~97% of rows
        # unclaimable, hundreds of empty round-trips per sample()).
        results: list[uuid.UUID] = []
        claimed: set[uuid.UUID] = set()
        max_attempts = num_to_select * 5 + 5
        attempts = 0
        while len(results) < num_to_select and attempts < max_attempts:
            attempts += 1
            idx = get_rng().integers(0, num_candidates)
            batch_size = min(num_candidates, num_to_select * 2)
            candidates = session.scalars(candidate_select_stmt.offset(idx).limit(batch_size)).all()
            candidates = [oid for oid in candidates if oid not in claimed]
            if not candidates:
                continue
            if idle_only:
                # Lock only the drawn candidates so concurrent workers can't pick the
                # same organism. SKIP LOCKED drops the ones another worker already
                # holds; the loop below draws a fresh batch for any shortfall.
                lockable = session.scalars(
                    select(Organism.id)
                    .where(Organism.id.in_(candidates))
                    .with_for_update(skip_locked=True)
                ).all()
            else:
                lockable = candidates
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Organism fetch attempt {attempts} locked {len(lockable)}/{len(candidates)}")
            for organism_id in lockable:
                if organism_id not in claimed:
                    claimed.add(organism_id)
                    results.append(organism_id)
                if len(results) >= num_to_select:
                    break

        if len(results) < num_to_select:
            raise ValueError(
                f"Could not claim {num_to_select} organisms in {attempts} attempts "
                f"(got {len(results)}); the population may be exhausted or heavily contended."
            )

        return results
