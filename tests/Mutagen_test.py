import unittest
from unittest.mock import patch

from numpy.random import default_rng
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from roxene import EntityBase, Mutagen, random_neuron_state
from roxene.genes import CreateNeuron as CreateNeuronGene, ConnectNeurons, CompositeGene, RotateCells
from roxene.mutagen import _Mutagen_Susceptibility, _susceptibility_cache
from roxene.mutagens import WiggleCreateNeuron, CNLayer
from roxene.util import set_rng

SEED = 11235


class Mutagen_test(unittest.TestCase):

    def setUp(self):
        set_rng(default_rng(SEED))
        _susceptibility_cache.clear()
        self.engine = create_engine("sqlite://")
        EntityBase.metadata.create_all(self.engine)

    def tearDown(self):
        self.engine.dispose()

    def test_susceptibility(self):
        gene = CreateNeuronGene(**random_neuron_state())

        # Test base_susceptibility=0.0: no mutation should occur
        low_sus = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=0.0)

        # Test base_susceptibility=1.0: mutation should occur
        hi_sus = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=1.0)
        with Session(self.engine) as session:
            session.add_all([low_sus, hi_sus])
            result = low_sus.mutate(gene, session)
            self.assertIs(result, gene)
            result = hi_sus.mutate(gene, session)
            self.assertIsNot(result, gene)

    def test_root_gene_gets_base_susceptibility(self):
        """A gene with no parent inherits its mutagen's base susceptibility unchanged"""
        gene = CreateNeuronGene(**random_neuron_state())
        mutagen = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=0.3)
        with Session(self.engine) as session:
            session.add(mutagen)
            self.assertAlmostEqual(mutagen.get_mutation_susceptibility(gene, session), 0.3)

    def test_zero_susceptibility_inherited_by_descendants(self):
        """Zero base susceptibility stays zero down the gene lineage, so nothing mutates"""
        mutagen = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=0.0)
        original = CreateNeuronGene(**random_neuron_state())
        child = mutagen.mutate_CreateNeuron(original)
        grandchild = mutagen.mutate_CreateNeuron(child)
        with Session(self.engine) as session:
            session.add(mutagen)
            for gene in (original, child, grandchild):
                self.assertEqual(mutagen.get_mutation_susceptibility(gene, session), 0.0)
            self.assertIs(mutagen.mutate(grandchild, session), grandchild)

    def test_susceptibility_persists_across_sessions(self):
        """Committed susceptibility values are read back from the database on cache miss"""
        gene = CreateNeuronGene(**random_neuron_state())
        mutagen = WiggleCreateNeuron(CNLayer.input_hidden)
        gene_id, mutagen_id = gene.id, mutagen.id
        with Session(self.engine) as session:
            session.add_all([mutagen, gene])
            value = mutagen.get_mutation_susceptibility(gene, session)
            self.assertAlmostEqual(value, mutagen.base_susceptibility)
            session.commit()

        _susceptibility_cache.clear()
        with Session(self.engine) as session:
            reloaded_mutagen = session.get(Mutagen, mutagen_id)
            reloaded_gene = session.get(CreateNeuronGene, gene_id)
            self.assertAlmostEqual(reloaded_mutagen.get_mutation_susceptibility(reloaded_gene, session), value)
            count = session.scalar(select(func.count()).select_from(_Mutagen_Susceptibility))
            self.assertEqual(count, 1)

    def test_susceptibility_chain_persists(self):
        """Wiggled susceptibilities down a gene lineage persist and reload identically"""
        original = CreateNeuronGene(**random_neuron_state())
        mutagen = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=0.5)
        parent = mutagen.mutate_CreateNeuron(original)
        child = mutagen.mutate_CreateNeuron(parent)
        child_id, parent_id, mutagen_id = child.id, parent.id, mutagen.id
        with Session(self.engine) as session:
            session.add_all([mutagen, original, parent, child])
            child_val = mutagen.get_mutation_susceptibility(child, session)
            parent_val = mutagen.get_mutation_susceptibility(parent, session)
            self.assertNotEqual(parent_val, mutagen.base_susceptibility)
            self.assertNotEqual(child_val, parent_val)
            session.commit()

        _susceptibility_cache.clear()
        with Session(self.engine) as session:
            reloaded_mutagen = session.get(Mutagen, mutagen_id)
            reloaded_parent = session.get(CreateNeuronGene, parent_id)
            reloaded_child = session.get(CreateNeuronGene, child_id)
            self.assertAlmostEqual(reloaded_mutagen.get_mutation_susceptibility(reloaded_parent, session), parent_val)
            self.assertAlmostEqual(reloaded_mutagen.get_mutation_susceptibility(reloaded_child, session), child_val)

    def test_susceptibility_and_severity_validation(self):
        # Invalid base_susceptibility values
        with self.assertRaises(ValueError):
            WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=-0.1)
        with self.assertRaises(ValueError):
            WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=1.1)

        # Invalid severity values
        with self.assertRaises(ValueError):
            WiggleCreateNeuron(CNLayer.input_hidden, severity=-4.1)
        with self.assertRaises(ValueError):
            WiggleCreateNeuron(CNLayer.input_hidden, severity=100)

        # Valid boundary values should work
        mutagen_min = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=0.0, severity=0.0)
        self.assertEqual(mutagen_min.base_susceptibility, 0.0)
        self.assertEqual(mutagen_min.severity, 0.0)

        mutagen_max = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=1.0, severity=1.0)
        self.assertEqual(mutagen_max.base_susceptibility, 1.0)
        self.assertEqual(mutagen_max.severity, 1.0)

    def test_mutate_dispatches_by_gene_type(self):
        mutagen = Mutagen(base_susceptibility=1.0)
        cases = [
            (CompositeGene(), "mutate_CompositeGene"),
            (CreateNeuronGene(**random_neuron_state()), "mutate_CreateNeuron"),
            (ConnectNeurons(tx_cell_index=0, rx_input_port=0), "mutate_ConnectNeurons"),
            (RotateCells(), "mutate_RotateCells"),
        ]

        with Session(self.engine) as session:
            session.add(mutagen)
            for gene, method_name in cases:
                with self.subTest(gene_type=type(gene).__name__):
                    method = getattr(mutagen, method_name)
                    with patch.object(Mutagen, method_name, wraps=method) as mock_method:
                        result = mutagen.mutate(gene, session)

                    mock_method.assert_called_once_with(gene)
                    self.assertIs(result, gene)

    def test_mutate_CompositeGene_recursive(self):
        mutagen = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=1.0)

        child1 = CreateNeuronGene(**random_neuron_state())
        child2 = CreateNeuronGene(**random_neuron_state())
        cg = CompositeGene([child1, child2], iterations=3)

        with Session(self.engine) as session:
            session.add(mutagen)
            result = mutagen.mutate(cg, session)

        # New CompositeGene created with mutated children
        self.assertIsNot(result, cg)
        self.assertIsInstance(result, CompositeGene)
        self.assertEqual(result.iterations, 3)
        self.assertEqual(len(result.child_genes), 2)
        self.assertIsNot(result.child_genes[0], child1)
        self.assertIsNot(result.child_genes[1], child2)
        self.assertEqual(result.parent_gene, cg)

    def test_mutate_CompositeGene_nested(self):
        mutagen = WiggleCreateNeuron(CNLayer.input_hidden, base_susceptibility=1.0)

        inner_child = CreateNeuronGene(**random_neuron_state())
        inner_cg = CompositeGene([inner_child], iterations=5)

        outer_connect = ConnectNeurons(tx_cell_index=0, rx_input_port=0)
        outer_cg = CompositeGene([inner_cg, outer_connect], iterations=1)

        with Session(self.engine) as session:
            session.add(mutagen)
            result = mutagen.mutate(outer_cg, session)

        # Outer should become new CompositeGene
        self.assertIsNot(result, outer_cg)
        self.assertIsInstance(result, CompositeGene)

        # Inner should be mutated (CreateNeuron child)
        mutated_inner = result.child_genes[0]
        self.assertIsInstance(mutated_inner, CompositeGene)
        self.assertEqual(mutated_inner.iterations, 5)
        self.assertEqual(mutated_inner.parent_gene, inner_cg)

