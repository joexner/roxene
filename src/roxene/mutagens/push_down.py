from sqlalchemy.orm import Session

from ..gene import Gene
from ..genes.composite_gene import CompositeGene
from ..mutagen import Mutagen


class PushDown(Mutagen):
    """
    Mutagen that wraps any Gene in a 1-iteration CompositeGene, effectively a no-op
    that adds more spots for later additions.
    """
    __mapper_args__ = {"polymorphic_identity": "push_down"}


    def __init__(self, base_susceptibility: float = 0.01):
        super().__init__(base_susceptibility)

    def mutate(self, gene: Gene, session: Session) -> Gene:
        mutant = super().mutate(gene, session)
        #TODO: Do this check in the Environment or something later
        # Check susceptibility before mutating
        if self.should_mutate(gene, session):
            # Wrap the gene in a CompositeGene with a single iteration
            mutant = CompositeGene(child_genes=[mutant], iterations=1, parent_gene=gene)
        return mutant

    def should_mutate(self, gene: Gene, session: Session) -> bool:
        # Don't wrap CompositeGenes that already have iterations == 1, because it seems pointless
        if isinstance(gene, CompositeGene) and gene.iterations == 1:
            return False
        return super().should_mutate(gene, session)
