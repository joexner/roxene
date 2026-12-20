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

        # Two-phase claim: phase 1 draws distinct random offsets (worker RNG) and fetches IDs
        # lock-free -- uniform over the population; phase 2 locks just those IDs by ID list.
        results: list[uuid.UUID] = []
        claimed: set[uuid.UUID] = set()
        max_attempts = num_to_select * 5 + 5
        attempts = 0
        while len(results) < num_to_select and attempts < max_attempts:
            attempts += 1
            # Phase 1 (lock-free): distinct random offsets, one candidate ID each.
            offsets: list[int] = []
            seen: set[int] = set()
            while len(offsets) < num_to_select:
                idx = int(get_rng().integers(0, num_candidates))
                if idx in seen:
                    continue
                seen.add(idx)
                offsets.append(idx)
            drawn: list[uuid.UUID] = []
            for idx in offsets:
                row = session.scalars(candidate_select_stmt.offset(idx).limit(1)).first()
                if row is not None:
                    drawn.append(row)
            if not drawn:
                continue
            # Phase 2: lock only the drawn IDs. Never FOR UPDATE an OFFSET -- it locks
            # every row the scan passes through (that was the claim storm).
            if idle_only:
                lockable = session.scalars(
                    select(Organism.id)
                    .where(Organism.id.in_(drawn))
                    .with_for_update(skip_locked=True)
                ).all()
            else:
                lockable = drawn
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Organism fetch attempt {attempts} locked {len(lockable)}/{len(drawn)}")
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
