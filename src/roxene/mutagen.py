import uuid
from threading import Lock
from typing import Optional

from cachetools import LRUCache
from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship, Session, validates

from .persistence import EntityBase, NumpySafeFloat, NumpySafeInt

from .gene import Gene
from .genes.composite_gene import CompositeGene
from .genes.connect_neurons import ConnectNeurons
from .genes.create_neuron import CreateNeuron
from .genes.rotate_cells import RotateCells
from .util import wiggle, get_rng

# Constant for susceptibility log wiggle used across all mutagens
SUSCEPTIBILITY_LOG_WIGGLE = 0.01

# Per-process cap on cached susceptibility values; an eviction costs one primary-key lookup
SUS_CACHE_MAXSIZE = 500_000

# cachetools is not thread-safe and worker trials run on separate threads
_susceptibility_cache: LRUCache[tuple[uuid.UUID, uuid.UUID], float] = LRUCache(SUS_CACHE_MAXSIZE)
_susceptibility_cache_lock = Lock()


class _Mutagen_Susceptibility(EntityBase):
    __tablename__ = "mutagen_susceptibility"

    mutagen_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("mutagen.id"), primary_key=True)
    gene_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("gene.id"), primary_key=True)
    susceptibility: Mapped[float] = mapped_column(NumpySafeFloat)

    mutagen: Mapped["Mutagen"] = relationship()
    gene: Mapped[Gene] = relationship()

    def __init__(self, mutagen: "Mutagen", gene: Gene, susceptibility: float):
        self.mutagen = mutagen
        self.gene = gene
        self.susceptibility = susceptibility


class Mutagen(EntityBase):
    __tablename__ = "mutagen"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    type: Mapped[str]
    base_susceptibility: Mapped[float] = mapped_column(NumpySafeFloat)
    severity: Mapped[Optional[float]] = mapped_column(NumpySafeFloat, nullable=True)

    # Columns for subclass use - not used in base Mutagen
    _i1: Mapped[Optional[int]] = mapped_column("i1", NumpySafeInt, nullable=True)
    _i2: Mapped[Optional[int]] = mapped_column("i2", NumpySafeInt, nullable=True)
    _i3: Mapped[Optional[int]] = mapped_column("i3", NumpySafeInt, nullable=True)

    __mapper_args__ = {
        "polymorphic_identity": "mutagen",
        "polymorphic_on": "type",
    }

    def __init__(self, base_susceptibility: float):
        self.id = uuid.uuid4()
        self.base_susceptibility = base_susceptibility

    @validates("severity", "base_susceptibility")
    def validate_range(self, key, value):
        if value is not None:
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{key} must be between 0.0 and 1.0, got {value}")
        return value

    def get_mutation_susceptibility(self, gene: Gene, session: Session) -> float:
        """Return cached or persisted susceptibility, else inherit from parent_gene with a wiggle."""
        key = (self.id, gene.id)
        with _susceptibility_cache_lock:
            cached = _susceptibility_cache.get(key)
        if cached is not None:
            return cached

        # This get would flush the sus rows one-at-a-time w/o this no_autoflush
        with session.no_autoflush:
            record = session.get(_Mutagen_Susceptibility, key)

        if record is not None:
            value = float(record.susceptibility)
        else:
            parent_gene = getattr(gene, "parent_gene", None)
            if parent_gene is None:
                value = float(self.base_susceptibility)
            else:
                parent_sus = self.get_mutation_susceptibility(parent_gene, session)
                value = float(wiggle(parent_sus, SUSCEPTIBILITY_LOG_WIGGLE))
            session.add(_Mutagen_Susceptibility(self, gene, value))

        with _susceptibility_cache_lock:
            _susceptibility_cache[key] = value
        return value

    def should_mutate(self, gene: Gene, session: Session) -> bool:
        susceptibility = self.get_mutation_susceptibility(gene, session)
        return get_rng().random() < susceptibility

    def mutate(self, gene: Gene, session: Session) -> Gene:
        if isinstance(gene, CompositeGene):
            any_changed = False
            new_genes = []
            for child in gene.child_genes:
                mutant = self.mutate(child, session)
                new_genes.append(mutant)
                any_changed |= (mutant is not child)
            if any_changed:
                gene = CompositeGene(new_genes, gene.iterations, gene)
            return self.mutate_CompositeGene(gene) if self.should_mutate(gene, session) else gene
        elif isinstance(gene, CreateNeuron):
            return self.mutate_CreateNeuron(gene) if self.should_mutate(gene, session) else gene
        elif isinstance(gene, ConnectNeurons):
            return self.mutate_ConnectNeurons(gene) if self.should_mutate(gene, session) else gene
        elif isinstance(gene, RotateCells):
            return self.mutate_RotateCells(gene) if self.should_mutate(gene, session) else gene
        else:
            return gene

    def mutate_CompositeGene(self, gene: CompositeGene):
        return gene

    def mutate_CreateNeuron(self, gene: CreateNeuron):
        return gene

    def mutate_ConnectNeurons(self, gene: ConnectNeurons):
        return gene

    def mutate_RotateCells(self, gene: RotateCells):
        return gene
