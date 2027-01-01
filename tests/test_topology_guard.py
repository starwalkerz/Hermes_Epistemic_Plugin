
"""
Tests for Hermes Epistemic topology guards.

These tests verify:

    - Immutable relational snapshots.
    - Directed and undirected neighborhood inspection.
    - Context membership validation.
    - Neighborhood validation.
    - Finite-topology axioms.
    - Open-neighborhood validation.
    - Derivation-cycle detection.
    - The distinction between ordinary relational cycles
      and explicitly designated derivation cycles.
    - Conversion from substrate-compatible public structures.
    - Direct snapshot-construction invariants.
    - Deterministic enumeration of overlapping derivation cycles.

The test suite uses only the Python standard library.
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from itertools import combinations

from hermes_epistemic.topology_guard import (
    ContextError,
    FiniteTopologySnapshot,
    IssueCode,
    RelationalEdge,
    RelationalSnapshot,
    StructureError,
    TopologyGuard,
)


@dataclass(frozen=True)
class FakeKnowledgeRelation:
    """Substrate-compatible directed relation."""

    source: str
    target: str
    relation_type: str


@dataclass(frozen=True)
class FakeKnowledgeStructure:
    """Substrate-compatible relational structure."""

    nodes: frozenset[str]
    relations: tuple[FakeKnowledgeRelation, ...]


@dataclass(frozen=True)
class FakeTopologicalSpace:
    """Substrate-compatible finite topological space."""

    universe: frozenset[object]
    topology: frozenset[frozenset[object]]


class RelationalSnapshotTests(unittest.TestCase):
    """Tests for relational snapshot construction and inspection."""

    def setUp(self) -> None:
        self.snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c", "d"),
            relations=(
                RelationalEdge("a", "b", "related_to"),
                RelationalEdge("b", "c", "part_of"),
                RelationalEdge("d", "a", "explains"),
            ),
        )

    def test_create_preserves_nodes_and_relations(self) -> None:
        self.assertEqual(
            self.snapshot.nodes,
            frozenset({"a", "b", "c", "d"}),
        )

        self.assertEqual(
            self.snapshot.relations,
            frozenset(
                {
                    RelationalEdge("a", "b", "related_to"),
                    RelationalEdge("b", "c", "part_of"),
                    RelationalEdge("d", "a", "explains"),
                }
            ),
        )

    def test_snapshot_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            self.snapshot.nodes.add("e")

        with self.assertRaises(AttributeError):
            self.snapshot.relations.add(
                RelationalEdge("a", "c", "related_to")
            )

    def test_create_rejects_duplicate_nodes(self) -> None:
        with self.assertRaises(StructureError):
            RelationalSnapshot.create(
                nodes=("a", "a"),
                relations=(),
            )

    def test_create_rejects_duplicate_relations(self) -> None:
        edge = RelationalEdge("a", "b", "related_to")

        with self.assertRaises(StructureError):
            RelationalSnapshot.create(
                nodes=("a", "b"),
                relations=(edge, edge),
            )

    def test_create_rejects_unknown_relation_source(self) -> None:
        with self.assertRaises(StructureError):
            RelationalSnapshot.create(
                nodes=("a",),
                relations=(
                    RelationalEdge("b", "a", "related_to"),
                ),
            )

    def test_create_rejects_unknown_relation_target(self) -> None:
        with self.assertRaises(StructureError):
            RelationalSnapshot.create(
                nodes=("a",),
                relations=(
                    RelationalEdge("a", "b", "related_to"),
                ),
            )

    def test_edge_rejects_empty_identifiers(self) -> None:
        with self.assertRaises(ValueError):
            RelationalEdge("", "b", "related_to")

        with self.assertRaises(ValueError):
            RelationalEdge("a", " ", "related_to")

        with self.assertRaises(ValueError):
            RelationalEdge("a", "b", "")

    def test_edge_rejects_non_string_identifiers(self) -> None:
        with self.assertRaises(TypeError):
            RelationalEdge(1, "b", "related_to")

        with self.assertRaises(TypeError):
            RelationalEdge("a", None, "related_to")

    def test_outgoing_neighbors_preserve_direction(self) -> None:
        self.assertEqual(
            self.snapshot.outgoing_neighbors("a"),
            frozenset({"b"}),
        )

        self.assertEqual(
            self.snapshot.outgoing_neighbors("b"),
            frozenset({"c"}),
        )

    def test_incoming_neighbors_preserve_direction(self) -> None:
        self.assertEqual(
            self.snapshot.incoming_neighbors("a"),
            frozenset({"d"}),
        )

        self.assertEqual(
            self.snapshot.incoming_neighbors("c"),
            frozenset({"b"}),
        )

    def test_neighbors_returns_incoming_and_outgoing_union(self) -> None:
        self.assertEqual(
            self.snapshot.neighbors("a"),
            frozenset({"b", "d"}),
        )

    def test_neighbor_inspection_rejects_unknown_node(self) -> None:
        with self.assertRaises(ValueError):
            self.snapshot.neighbors("unknown")

        with self.assertRaises(ValueError):
            self.snapshot.outgoing_neighbors("unknown")

        with self.assertRaises(ValueError):
            self.snapshot.incoming_neighbors("unknown")

    def test_multiple_relation_types_can_connect_same_nodes(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b"),
            relations=(
                RelationalEdge("a", "b", "related_to"),
                RelationalEdge("a", "b", "explains"),
            ),
        )

        self.assertEqual(
            snapshot.outgoing_neighbors("a"),
            frozenset({"b"}),
        )

        self.assertEqual(len(snapshot.relations), 2)


class RelationalSnapshotConstructorTests(unittest.TestCase):
    """Tests direct construction invariants."""

    def test_constructor_rejects_mutable_nodes(self) -> None:
        with self.assertRaises(TypeError):
            RelationalSnapshot(
                nodes={"a", "b"},
                relations=frozenset(),
            )

    def test_constructor_rejects_mutable_relations(self) -> None:
        with self.assertRaises(TypeError):
            RelationalSnapshot(
                nodes=frozenset({"a", "b"}),
                relations={RelationalEdge("a", "b", "related_to")},
            )

    def test_constructor_rejects_non_string_node(self) -> None:
        with self.assertRaises(TypeError):
            RelationalSnapshot(
                nodes=frozenset({"a", 1}),
                relations=frozenset(),
            )

    def test_constructor_rejects_empty_node(self) -> None:
        with self.assertRaises(ValueError):
            RelationalSnapshot(
                nodes=frozenset({"a", " "}),
                relations=frozenset(),
            )

    def test_constructor_rejects_invalid_relation_entry(self) -> None:
        with self.assertRaises(TypeError):
            RelationalSnapshot(
                nodes=frozenset({"a", "b"}),
                relations=frozenset({object()}),
            )


class KnowledgeStructureConversionTests(unittest.TestCase):
    """Tests conversion from a Zeta-compatible structure."""

    def test_converts_nodes_and_typed_relations(self) -> None:
        structure = FakeKnowledgeStructure(
            nodes=frozenset({"alpha", "beta", "gamma"}),
            relations=(
                FakeKnowledgeRelation(
                    "alpha",
                    "beta",
                    "related_to",
                ),
                FakeKnowledgeRelation(
                    "beta",
                    "gamma",
                    "derived_from",
                ),
            ),
        )

        snapshot = RelationalSnapshot.from_knowledge_structure(
            structure
        )

        self.assertEqual(
            snapshot.nodes,
            frozenset({"alpha", "beta", "gamma"}),
        )

        self.assertIn(
            RelationalEdge(
                "alpha",
                "beta",
                "related_to",
            ),
            snapshot.relations,
        )

        self.assertIn(
            RelationalEdge(
                "beta",
                "gamma",
                "derived_from",
            ),
            snapshot.relations,
        )

    def test_conversion_rejects_missing_nodes_attribute(self) -> None:
        class MissingNodes:
            relations = ()

        with self.assertRaises(TypeError):
            RelationalSnapshot.from_knowledge_structure(
                MissingNodes()
            )

    def test_conversion_rejects_missing_relations_attribute(self) -> None:
        class MissingRelations:
            nodes = frozenset()

        with self.assertRaises(TypeError):
            RelationalSnapshot.from_knowledge_structure(
                MissingRelations()
            )

    def test_conversion_rejects_malformed_relation(self) -> None:
        class MalformedStructure:
            nodes = frozenset({"a", "b"})
            relations = (object(),)

        with self.assertRaises(TypeError):
            RelationalSnapshot.from_knowledge_structure(
                MalformedStructure()
            )


class ContextValidationTests(unittest.TestCase):
    """Tests explicit context membership checks."""

    def setUp(self) -> None:
        self.snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "related_to"),
            ),
        )

    def test_valid_context_returns_success(self) -> None:
        report = TopologyGuard.validate_context(
            self.snapshot,
            ("a", "b"),
        )

        self.assertTrue(report.valid)
        self.assertEqual(report.issues, ())

    def test_context_can_contain_disconnected_nodes(self) -> None:
        report = TopologyGuard.validate_context(
            self.snapshot,
            ("a", "c"),
        )

        self.assertTrue(report.valid)

    def test_unknown_context_node_is_reported(self) -> None:
        report = TopologyGuard.validate_context(
            self.snapshot,
            ("a", "unknown"),
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].code,
            IssueCode.UNKNOWN_CONTEXT_NODE,
        )
        self.assertEqual(
            report.issues[0].nodes,
            ("unknown",),
        )

    def test_multiple_unknown_context_nodes_are_sorted(self) -> None:
        report = TopologyGuard.validate_context(
            self.snapshot,
            ("z", "x", "a"),
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].nodes,
            ("x", "z"),
        )

    def test_context_rejects_duplicate_nodes(self) -> None:
        with self.assertRaises(ContextError):
            TopologyGuard.validate_context(
                self.snapshot,
                ("a", "a"),
            )

    def test_context_rejects_empty_node_identifier(self) -> None:
        with self.assertRaises(ValueError):
            TopologyGuard.validate_context(
                self.snapshot,
                ("a", ""),
            )

    def test_context_rejects_non_string_node_identifier(self) -> None:
        with self.assertRaises(TypeError):
            TopologyGuard.validate_context(
                self.snapshot,
                ("a", 1),
            )

    def test_context_requires_relational_snapshot(self) -> None:
        with self.assertRaises(TypeError):
            TopologyGuard.validate_context(
                object(),
                (),
            )


class NeighborhoodValidationTests(unittest.TestCase):
    """Tests relational neighborhood validation."""

    def setUp(self) -> None:
        self.snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c", "d"),
            relations=(
                RelationalEdge("a", "b", "related_to"),
                RelationalEdge("c", "a", "explains"),
                RelationalEdge("a", "d", "part_of"),
            ),
        )

    def test_existing_node_without_expected_set_is_valid(self) -> None:
        report = TopologyGuard.validate_neighborhood(
            self.snapshot,
            "a",
        )

        self.assertTrue(report.valid)

    def test_exact_neighborhood_is_valid(self) -> None:
        report = TopologyGuard.validate_neighborhood(
            self.snapshot,
            "a",
            ("b", "c", "d"),
        )

        self.assertTrue(report.valid)

    def test_neighborhood_mismatch_is_reported(self) -> None:
        report = TopologyGuard.validate_neighborhood(
            self.snapshot,
            "a",
            ("b",),
        )

        self.assertFalse(report.valid)

        codes = {
            issue.code
            for issue in report.issues
        }

        self.assertIn(
            IssueCode.NEIGHBORHOOD_MISMATCH,
            codes,
        )

        mismatch = next(
            issue
            for issue in report.issues
            if issue.code == IssueCode.NEIGHBORHOOD_MISMATCH
        )

        self.assertEqual(
            mismatch.nodes,
            ("c", "d"),
        )

    def test_unknown_expected_neighbor_is_reported(self) -> None:
        report = TopologyGuard.validate_neighborhood(
            self.snapshot,
            "a",
            ("b", "unknown"),
        )

        self.assertFalse(report.valid)

        codes = {
            issue.code
            for issue in report.issues
        }

        self.assertIn(
            IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
            codes,
        )

    def test_unknown_requested_node_is_reported(self) -> None:
        report = TopologyGuard.validate_neighborhood(
            self.snapshot,
            "unknown",
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].code,
            IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
        )

    def test_expected_neighborhood_rejects_duplicates(self) -> None:
        with self.assertRaises(ContextError):
            TopologyGuard.validate_neighborhood(
                self.snapshot,
                "a",
                ("b", "b"),
            )

    def test_expected_neighborhood_rejects_invalid_identifiers(self) -> None:
        with self.assertRaises(ValueError):
            TopologyGuard.validate_neighborhood(
                self.snapshot,
                "a",
                ("",),
            )


class FiniteTopologySnapshotTests(unittest.TestCase):
    """Tests finite topology construction and conversion."""

    def setUp(self) -> None:
        self.universe = frozenset({"a", "b"})

        self.snapshot = FiniteTopologySnapshot(
            universe=self.universe,
            open_sets=frozenset(
                {
                    frozenset(),
                    frozenset({"a"}),
                    frozenset({"a", "b"}),
                }
            ),
        )

    def test_snapshot_preserves_universe(self) -> None:
        self.assertEqual(
            self.snapshot.universe,
            frozenset({"a", "b"}),
        )

    def test_snapshot_preserves_open_sets(self) -> None:
        self.assertEqual(
            self.snapshot.open_sets,
            frozenset(
                {
                    frozenset(),
                    frozenset({"a"}),
                    frozenset({"a", "b"}),
                }
            ),
        )

    def test_snapshot_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            self.snapshot.universe.add("c")

        with self.assertRaises(AttributeError):
            self.snapshot.open_sets.add(frozenset({"b"}))

    def test_constructor_rejects_mutable_universe(self) -> None:
        with self.assertRaises(TypeError):
            FiniteTopologySnapshot(
                universe={"a", "b"},
                open_sets=frozenset(
                    {
                        frozenset(),
                        frozenset({"a", "b"}),
                    }
                ),
            )

    def test_constructor_rejects_mutable_open_sets(self) -> None:
        with self.assertRaises(TypeError):
            FiniteTopologySnapshot(
                universe=frozenset({"a"}),
                open_sets={frozenset(), frozenset({"a"})},
            )

    def test_constructor_rejects_non_frozen_open_set(self) -> None:
        class HashableSet(set):
            __hash__ = object.__hash__

        mutable_open_set = HashableSet({"a"})

        with self.assertRaises(TypeError):
            FiniteTopologySnapshot(
                universe=frozenset({"a"}),
                open_sets=frozenset(
                    {
                        frozenset(),
                        mutable_open_set,
                    }
                ),
            )

    def test_constructor_rejects_open_set_outside_universe(self) -> None:
        with self.assertRaises(StructureError):
            FiniteTopologySnapshot(
                universe=frozenset({"a"}),
                open_sets=frozenset(
                    {
                        frozenset(),
                        frozenset({"a", "b"}),
                    }
                ),
            )

    def test_is_open_returns_true_for_registered_open_set(self) -> None:
        self.assertTrue(
            self.snapshot.is_open({"a"})
        )

    def test_is_open_returns_false_for_unregistered_subset(self) -> None:
        self.assertFalse(
            self.snapshot.is_open({"b"})
        )

    def test_is_open_returns_false_outside_universe(self) -> None:
        self.assertFalse(
            self.snapshot.is_open({"unknown"})
        )

    def test_minimal_neighborhood_is_intersection_of_open_sets(self) -> None:
        self.assertEqual(
            self.snapshot.minimal_neighborhood("a"),
            frozenset({"a"}),
        )

        self.assertEqual(
            self.snapshot.minimal_neighborhood("b"),
            frozenset({"a", "b"}),
        )

    def test_minimal_neighborhood_rejects_unknown_entity(self) -> None:
        with self.assertRaises(ValueError):
            self.snapshot.minimal_neighborhood("unknown")


class AviaryConversionTests(unittest.TestCase):
    """Tests conversion from an Aviary-compatible topological space."""

    def test_converts_universe_and_topology(self) -> None:
        space = FakeTopologicalSpace(
            universe=frozenset({"a", "b"}),
            topology=frozenset(
                {
                    frozenset(),
                    frozenset({"a"}),
                    frozenset({"a", "b"}),
                }
            ),
        )

        snapshot = FiniteTopologySnapshot.from_aviary(space)

        self.assertEqual(
            snapshot.universe,
            frozenset({"a", "b"}),
        )

        self.assertEqual(
            snapshot.open_sets,
            space.topology,
        )

    def test_conversion_preserves_opaque_hashable_entities(self) -> None:
        first = ("entity", 1)
        second = ("entity", 2)

        space = FakeTopologicalSpace(
            universe=frozenset({first, second}),
            topology=frozenset(
                {
                    frozenset(),
                    frozenset({first}),
                    frozenset({first, second}),
                }
            ),
        )

        snapshot = FiniteTopologySnapshot.from_aviary(space)

        self.assertIn(first, snapshot.universe)
        self.assertIn(second, snapshot.universe)

    def test_conversion_rejects_missing_universe(self) -> None:
        class MissingUniverse:
            topology = frozenset()

        with self.assertRaises(TypeError):
            FiniteTopologySnapshot.from_aviary(
                MissingUniverse()
            )

    def test_conversion_rejects_missing_topology(self) -> None:
        class MissingTopology:
            universe = frozenset()

        with self.assertRaises(TypeError):
            FiniteTopologySnapshot.from_aviary(
                MissingTopology()
            )

    def test_conversion_rejects_open_sets_outside_universe(self) -> None:
        space = FakeTopologicalSpace(
            universe=frozenset({"a"}),
            topology=frozenset(
                {
                    frozenset(),
                    frozenset({"a", "b"}),
                }
            ),
        )

        with self.assertRaises(StructureError):
            FiniteTopologySnapshot.from_aviary(space)


class FiniteTopologyValidationTests(unittest.TestCase):
    """Tests the finite-topology axioms."""

    def test_valid_finite_topology_passes(self) -> None:
        snapshot = FiniteTopologySnapshot(
            universe=frozenset({"a", "b"}),
            open_sets=frozenset(
                {
                    frozenset(),
                    frozenset({"a"}),
                    frozenset({"a", "b"}),
                }
            ),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertTrue(report.valid)
        self.assertEqual(report.issues, ())

    def test_discrete_topology_passes(self) -> None:
        universe = frozenset({"a", "b", "c"})

        snapshot = FiniteTopologySnapshot(
            universe=universe,
            open_sets=frozenset(
                frozenset(subset)
                for size in range(len(universe) + 1)
                for subset in combinations(universe, size)
            ),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertTrue(report.valid)

    def test_indiscrete_topology_passes(self) -> None:
        universe = frozenset({"a", "b", "c"})

        snapshot = FiniteTopologySnapshot(
            universe=universe,
            open_sets=frozenset(
                {
                    frozenset(),
                    universe,
                }
            ),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertTrue(report.valid)

    def test_missing_empty_set_fails(self) -> None:
        snapshot = FiniteTopologySnapshot(
            universe=frozenset({"a", "b"}),
            open_sets=frozenset(
                {
                    frozenset({"a"}),
                    frozenset({"a", "b"}),
                }
            ),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertFalse(report.valid)
        self.assertIn(
            "Topology does not contain the empty set.",
            {issue.message for issue in report.issues},
        )

    def test_missing_universe_fails(self) -> None:
        snapshot = FiniteTopologySnapshot(
            universe=frozenset({"a", "b"}),
            open_sets=frozenset(
                {
                    frozenset(),
                    frozenset({"a"}),
                }
            ),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertFalse(report.valid)
        self.assertIn(
            "Topology does not contain the universe.",
            {issue.message for issue in report.issues},
        )

    def test_missing_union_fails(self) -> None:
        snapshot = FiniteTopologySnapshot(
            universe=frozenset({"a", "b", "c"}),
            open_sets=frozenset(
                {
                    frozenset(),
                    frozenset({"a"}),
                    frozenset({"b"}),
                    frozenset({"a", "b", "c"}),
                }
            ),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertFalse(report.valid)
        self.assertIn(
            "Topology is not closed under binary unions.",
            {issue.message for issue in report.issues},
        )

    def test_missing_intersection_fails(self) -> None:
        snapshot = FiniteTopologySnapshot(
            universe=frozenset({"a", "b", "c"}),
            open_sets=frozenset(
                {
                    frozenset(),
                    frozenset({"a", "b"}),
                    frozenset({"b", "c"}),
                    frozenset({"a", "b", "c"}),
                }
            ),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertFalse(report.valid)
        self.assertIn(
            "Topology is not closed under binary intersections.",
            {issue.message for issue in report.issues},
        )

    def test_empty_universe_topology_passes(self) -> None:
        snapshot = FiniteTopologySnapshot(
            universe=frozenset(),
            open_sets=frozenset({frozenset()}),
        )

        report = TopologyGuard.validate_finite_topology(snapshot)

        self.assertTrue(report.valid)

    def test_validation_requires_finite_topology_snapshot(self) -> None:
        with self.assertRaises(TypeError):
            TopologyGuard.validate_finite_topology(object())


class OpenNeighborhoodValidationTests(unittest.TestCase):
    """Tests validation of open neighborhoods."""

    def setUp(self) -> None:
        self.snapshot = FiniteTopologySnapshot(
            universe=frozenset({"a", "b"}),
            open_sets=frozenset(
                {
                    frozenset(),
                    frozenset({"a"}),
                    frozenset({"a", "b"}),
                }
            ),
        )

    def test_valid_open_neighborhood_passes(self) -> None:
        report = TopologyGuard.validate_open_neighborhood(
            self.snapshot,
            "a",
            {"a"},
        )

        self.assertTrue(report.valid)

    def test_universe_is_an_open_neighborhood(self) -> None:
        report = TopologyGuard.validate_open_neighborhood(
            self.snapshot,
            "b",
            {"a", "b"},
        )

        self.assertTrue(report.valid)

    def test_non_open_neighborhood_fails(self) -> None:
        report = TopologyGuard.validate_open_neighborhood(
            self.snapshot,
            "b",
            {"b"},
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].code,
            IssueCode.INVALID_TOPOLOGY,
        )

    def test_neighborhood_must_contain_entity(self) -> None:
        report = TopologyGuard.validate_open_neighborhood(
            self.snapshot,
            "a",
            {"a", "b"},
        )

        self.assertTrue(report.valid)

        report = TopologyGuard.validate_open_neighborhood(
            self.snapshot,
            "b",
            {"a"},
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].code,
            IssueCode.NEIGHBORHOOD_MISMATCH,
        )

    def test_unknown_entity_fails(self) -> None:
        report = TopologyGuard.validate_open_neighborhood(
            self.snapshot,
            "unknown",
            {"a"},
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].code,
            IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
        )

    def test_neighborhood_outside_universe_fails(self) -> None:
        report = TopologyGuard.validate_open_neighborhood(
            self.snapshot,
            "a",
            {"a", "unknown"},
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].code,
            IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
        )

    def test_validation_requires_finite_topology_snapshot(self) -> None:
        with self.assertRaises(TypeError):
            TopologyGuard.validate_open_neighborhood(
                object(),
                "a",
                {"a"},
            )


class DerivationCycleTests(unittest.TestCase):
    """Tests explicitly selected derivation dependency cycles."""

    def test_acyclic_derivation_passes(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "c", "derived_from"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            ("derived_from",),
        )

        self.assertTrue(report.valid)

    def test_directed_derivation_cycle_fails(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "c", "derived_from"),
                RelationalEdge("c", "a", "derived_from"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            ("derived_from",),
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].code,
            IssueCode.DERIVATION_CYCLE,
        )

    def test_self_loop_is_a_derivation_cycle(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a",),
            relations=(
                RelationalEdge("a", "a", "derived_from"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            ("derived_from",),
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues[0].nodes,
            ("a",),
        )

    def test_ordinary_knowledge_cycle_is_permitted(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "related_to"),
                RelationalEdge("b", "c", "related_to"),
                RelationalEdge("c", "a", "related_to"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            ("derived_from",),
        )

        self.assertTrue(report.valid)

    def test_selected_relation_types_are_the_only_edges_examined(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "related_to"),
                RelationalEdge("b", "c", "derived_from"),
                RelationalEdge("c", "a", "related_to"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            ("derived_from",),
        )

        self.assertTrue(report.valid)

    def test_cycle_can_span_multiple_selected_relation_types(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "c", "explains"),
                RelationalEdge("c", "a", "derived_from"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            ("derived_from", "explains"),
        )

        self.assertFalse(report.valid)

    def test_unselected_relation_breaks_derivation_cycle(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "c", "related_to"),
                RelationalEdge("c", "a", "derived_from"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            ("derived_from",),
        )

        self.assertTrue(report.valid)

    def test_empty_relation_type_selection_passes(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "a", "derived_from"),
            ),
        )

        report = TopologyGuard.validate_derivation_acyclic(
            snapshot,
            (),
        )

        self.assertTrue(report.valid)

    def test_relation_type_selection_rejects_string(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a",),
            relations=(),
        )

        with self.assertRaises(TypeError):
            TopologyGuard.validate_derivation_acyclic(
                snapshot,
                "derived_from",
            )

    def test_relation_type_selection_rejects_duplicates(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a",),
            relations=(),
        )

        with self.assertRaises(ValueError):
            TopologyGuard.validate_derivation_acyclic(
                snapshot,
                ("derived_from", "derived_from"),
            )

    def test_relation_type_selection_rejects_empty_value(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a",),
            relations=(),
        )

        with self.assertRaises(ValueError):
            TopologyGuard.validate_derivation_acyclic(
                snapshot,
                ("",),
            )

    def test_cycle_inspection_returns_cycles_without_rejecting(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "c", "derived_from"),
                RelationalEdge("c", "a", "derived_from"),
            ),
        )

        cycles = TopologyGuard.inspect_derivation_cycles(
            snapshot,
            ("derived_from",),
        )

        self.assertEqual(
            cycles,
            (("a", "b", "c"),),
        )

    def test_cycle_inspection_returns_empty_for_acyclic_structure(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "c", "derived_from"),
            ),
        )

        cycles = TopologyGuard.inspect_derivation_cycles(
            snapshot,
            ("derived_from",),
        )

        self.assertEqual(cycles, ())

    def test_multiple_cycles_are_returned_deterministically(self) -> None:
        snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c", "d"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "a", "derived_from"),
                RelationalEdge("c", "d", "derived_from"),
                RelationalEdge("d", "c", "derived_from"),
            ),
        )

        cycles = TopologyGuard.inspect_derivation_cycles(
            snapshot,
            ("derived_from",),
        )

        self.assertEqual(
            cycles,
            (
                ("a", "b"),
                ("c", "d"),
            ),
        )


class OverlappingDerivationCycleTests(unittest.TestCase):
    """Tests enumeration of overlapping simple directed cycles."""

    def setUp(self) -> None:
        self.snapshot = RelationalSnapshot.create(
            nodes=("a", "b", "c", "d"),
            relations=(
                RelationalEdge("a", "b", "derived_from"),
                RelationalEdge("b", "c", "derived_from"),
                RelationalEdge("c", "a", "derived_from"),
                RelationalEdge("a", "d", "derived_from"),
                RelationalEdge("d", "c", "derived_from"),
            ),
        )

    def test_shared_vertex_cycles_are_both_discovered(self) -> None:
        cycles = TopologyGuard.inspect_derivation_cycles(
            self.snapshot,
            ("derived_from",),
        )

        self.assertEqual(
            cycles,
            (
                ("a", "b", "c"),
                ("a", "d", "c"),
            ),
        )

    def test_cycle_enumeration_is_independent_of_insertion_order(self) -> None:
        edges = (
            RelationalEdge("a", "b", "derived_from"),
            RelationalEdge("b", "c", "derived_from"),
            RelationalEdge("c", "a", "derived_from"),
            RelationalEdge("a", "d", "derived_from"),
            RelationalEdge("d", "c", "derived_from"),
        )

        first = RelationalSnapshot.create(
            nodes=("a", "b", "c", "d"),
            relations=edges,
        )

        second = RelationalSnapshot.create(
            nodes=("d", "c", "b", "a"),
            relations=reversed(edges),
        )

        first_cycles = TopologyGuard.inspect_derivation_cycles(
            first,
            ("derived_from",),
        )

        second_cycles = TopologyGuard.inspect_derivation_cycles(
            second,
            ("derived_from",),
        )

        self.assertEqual(first_cycles, second_cycles)

    def test_overlapping_cycles_produce_distinct_issues(self) -> None:
        report = TopologyGuard.validate_derivation_acyclic(
            self.snapshot,
            ("derived_from",),
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            tuple(issue.nodes for issue in report.issues),
            (
                ("a", "b", "c"),
                ("a", "d", "c"),
            ),
        )


class ReportTests(unittest.TestCase):
    """Tests deterministic report construction."""

    def test_success_report_has_no_issues(self) -> None:
        report = TopologyGuard.validate_context(
            RelationalSnapshot.create(("a",), ()),
            ("a",),
        )

        self.assertTrue(report.valid)
        self.assertEqual(report.issues, ())

    def test_failure_report_orders_issues_deterministically(self) -> None:
        report = TopologyGuard.validate_context(
            RelationalSnapshot.create(("a",), ()),
            ("z", "y"),
        )

        self.assertFalse(report.valid)
        self.assertEqual(
            report.issues,
            tuple(
                sorted(
                    report.issues,
                    key=lambda issue: (
                        issue.code.value,
                        issue.nodes,
                        issue.message,
                    ),
                )
            ),
        )

    def test_report_is_immutable(self) -> None:
        report = TopologyGuard.validate_context(
            RelationalSnapshot.create(("a",), ()),
            ("unknown",),
        )

        with self.assertRaises(AttributeError):
            report.issues = ()


if __name__ == "__main__":
    unittest.main()
