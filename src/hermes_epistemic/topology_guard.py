
"""
Structural topology guards for Hermes Epistemic.

This module validates explicit relational and finite-topological
structures without assigning semantic meaning to their contents.

It keeps two mathematical representations distinct:

    - Relational structures: directed, typed relations between nodes.
    - Finite topologies: families of open subsets over a universe.

The guard supports:

    - Snapshotting Zeta_Knowledge_Structure structures.
    - Snapshotting Aviary-Indra finite topologies.
    - Context membership validation.
    - Directed neighborhood inspection.
    - Finite-topology axiom validation.
    - Derivation-cycle detection over explicitly selected relation types.

Cycles in ordinary knowledge relations are permitted. A cycle is
rejected only when the caller explicitly designates the relevant
relation types as derivation dependencies.

No external runtime or third-party dependency is required.

Python 3.11+
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import Any


class TopologyGuardError(Exception):
    """Base exception for topology guard failures."""


class StructureError(TopologyGuardError, ValueError):
    """Raised when a structural snapshot is invalid."""


class ContextError(TopologyGuardError, ValueError):
    """Raised when a context declaration is invalid."""


class IssueCode(str, Enum):
    """Stable identifiers for structural validation issues."""

    UNKNOWN_CONTEXT_NODE = "unknown_context_node"
    UNKNOWN_NEIGHBORHOOD_NODE = "unknown_neighborhood_node"
    NEIGHBORHOOD_MISMATCH = "neighborhood_mismatch"
    INVALID_TOPOLOGY = "invalid_topology"
    DERIVATION_CYCLE = "derivation_cycle"


@dataclass(frozen=True, slots=True)
class TopologyIssue:
    """One explicit structural validation issue."""

    code: IssueCode
    message: str
    nodes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TopologyReport:
    """Deterministic result of a structural validation operation."""

    valid: bool
    issues: tuple[TopologyIssue, ...] = ()

    @classmethod
    def success(cls) -> TopologyReport:
        """Return a successful report."""
        return cls(valid=True)

    @classmethod
    def failure(
        cls,
        issues: Iterable[TopologyIssue],
    ) -> TopologyReport:
        """Return a failed report with deterministically ordered issues."""
        ordered = tuple(
            sorted(
                issues,
                key=lambda issue: (
                    issue.code.value,
                    issue.nodes,
                    issue.message,
                ),
            )
        )
        return cls(valid=not ordered, issues=ordered)


@dataclass(frozen=True, slots=True)
class RelationalEdge:
    """An explicitly declared directed, typed relation."""

    source: str
    target: str
    relation_type: str

    def __post_init__(self) -> None:
        for field_name in ("source", "target", "relation_type"):
            value = getattr(self, field_name)

            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string.")

            if not value.strip():
                raise ValueError(f"{field_name} must not be empty.")


@dataclass(frozen=True, slots=True)
class RelationalSnapshot:
    """
    Immutable snapshot of a finite directed relational structure.

    Node membership and relational connectivity remain distinct.
    Multiple relation types may connect the same ordered node pair.
    """

    nodes: frozenset[str]
    relations: frozenset[RelationalEdge]

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, frozenset):
            raise TypeError("nodes must be a frozenset.")

        if not isinstance(self.relations, frozenset):
            raise TypeError("relations must be a frozenset.")

        for node in self.nodes:
            if not isinstance(node, str):
                raise TypeError("Every node identifier must be a string.")

            if not node.strip():
                raise ValueError("Node identifiers must not be empty.")

        for relation in self.relations:
            if not isinstance(relation, RelationalEdge):
                raise TypeError(
                    "Every relation must be a RelationalEdge."
                )

            if relation.source not in self.nodes:
                raise StructureError(
                    f"Unknown relation source: {relation.source!r}."
                )

            if relation.target not in self.nodes:
                raise StructureError(
                    f"Unknown relation target: {relation.target!r}."
                )

    @classmethod
    def create(
        cls,
        nodes: Iterable[str],
        relations: Iterable[RelationalEdge],
    ) -> RelationalSnapshot:
        """Create a snapshot from explicit node and relation collections."""
        node_values = tuple(nodes)
        relation_values = tuple(relations)

        if len(node_values) != len(set(node_values)):
            raise StructureError("Duplicate node identifiers.")

        if len(relation_values) != len(set(relation_values)):
            raise StructureError("Duplicate relations.")

        return cls(
            nodes=frozenset(node_values),
            relations=frozenset(relation_values),
        )

    @classmethod
    def from_knowledge_structure(
        cls,
        structure: Any,
    ) -> RelationalSnapshot:
        """
        Snapshot a Zeta_Knowledge_Structure Structure instance.

        The conversion uses its documented public attributes:
        ``nodes``, ``relations``, and each relation's
        ``source``, ``target``, and ``relation_type``.
        """
        if not hasattr(structure, "nodes"):
            raise TypeError("Structure must expose a nodes collection.")

        if not hasattr(structure, "relations"):
            raise TypeError(
                "Structure must expose a relations collection."
            )

        converted: list[RelationalEdge] = []

        for relation in structure.relations:
            try:
                converted.append(
                    RelationalEdge(
                        source=relation.source,
                        target=relation.target,
                        relation_type=relation.relation_type,
                    )
                )
            except AttributeError as exc:
                raise TypeError(
                    "Every relation must expose source, target, "
                    "and relation_type."
                ) from exc

        return cls.create(
            nodes=structure.nodes,
            relations=converted,
        )

    def outgoing_neighbors(self, node: str) -> frozenset[str]:
        """Return nodes reached by outgoing relations."""
        _require_node(node)

        if node not in self.nodes:
            raise ValueError(f"Unknown node: {node!r}.")

        return frozenset(
            relation.target
            for relation in self.relations
            if relation.source == node
        )

    def incoming_neighbors(self, node: str) -> frozenset[str]:
        """Return nodes connected by incoming relations."""
        _require_node(node)

        if node not in self.nodes:
            raise ValueError(f"Unknown node: {node!r}.")

        return frozenset(
            relation.source
            for relation in self.relations
            if relation.target == node
        )

    def neighbors(self, node: str) -> frozenset[str]:
        """Return the union of incoming and outgoing neighbors."""
        return (
            self.outgoing_neighbors(node)
            | self.incoming_neighbors(node)
        )


@dataclass(frozen=True, slots=True)
class FiniteTopologySnapshot:
    """
    Immutable snapshot of a finite topology.

    Entities remain opaque hashable identifiers. They are not
    converted into graph nodes or interpreted as semantic labels.
    """

    universe: frozenset[Hashable]
    open_sets: frozenset[frozenset[Hashable]]

    def __post_init__(self) -> None:
        if not isinstance(self.universe, frozenset):
            raise TypeError("universe must be a frozenset.")

        if not isinstance(self.open_sets, frozenset):
            raise TypeError("open_sets must be a frozenset.")

        for open_set in self.open_sets:
            if not isinstance(open_set, frozenset):
                raise TypeError(
                    "Every open set must be a frozenset."
                )

            if not open_set <= self.universe:
                raise StructureError(
                    "An open set contains entities outside the universe."
                )

    @classmethod
    def from_aviary(
        cls,
        space: Any,
    ) -> FiniteTopologySnapshot:
        """
        Snapshot an Aviary-Indra TopologicalSpace instance.

        The conversion uses the documented public properties:
        ``universe`` and ``topology``.
        """
        if not hasattr(space, "universe"):
            raise TypeError(
                "Topological space must expose a universe."
            )

        if not hasattr(space, "topology"):
            raise TypeError(
                "Topological space must expose a topology."
            )

        universe = frozenset(space.universe)
        open_sets = frozenset(
            frozenset(open_set)
            for open_set in space.topology
        )

        return cls(
            universe=universe,
            open_sets=open_sets,
        )

    def is_open(self, subset: Iterable[Hashable]) -> bool:
        """Return whether a subset belongs to the topology."""
        candidate = frozenset(subset)

        if not candidate <= self.universe:
            return False

        return candidate in self.open_sets

    def minimal_neighborhood(
        self,
        entity: Hashable,
    ) -> frozenset[Hashable]:
        """Return the intersection of open sets containing an entity."""
        if entity not in self.universe:
            raise ValueError(
                "Entity is outside the topology universe."
            )

        containing = tuple(
            open_set
            for open_set in self.open_sets
            if entity in open_set
        )

        if not containing:
            raise StructureError(
                "No open set contains an entity in the universe."
            )

        neighborhood = self.universe

        for open_set in containing:
            neighborhood = neighborhood & open_set

        return neighborhood


def _require_node(node: str) -> None:
    """Validate a relational node identifier."""
    if not isinstance(node, str):
        raise TypeError("Node identifier must be a string.")

    if not node.strip():
        raise ValueError("Node identifier must not be empty.")


def _normalize_relation_types(
    relation_types: Iterable[str],
) -> frozenset[str]:
    """Validate an explicit collection of relation types."""
    if isinstance(relation_types, (str, bytes)):
        raise TypeError(
            "relation_types must be an iterable of strings."
        )

    values = tuple(relation_types)

    for value in values:
        if not isinstance(value, str):
            raise TypeError(
                "Every relation type must be a string."
            )

        if not value.strip():
            raise ValueError(
                "Relation types must not be empty."
            )

    if len(values) != len(set(values)):
        raise ValueError("Duplicate relation types are not allowed.")

    return frozenset(values)


def _find_directed_cycles(
    snapshot: RelationalSnapshot,
    relation_types: frozenset[str],
) -> tuple[tuple[str, ...], ...]:
    """
    Find distinct simple directed cycles in selected relation types.

    Traversal is iterative to avoid recursion-depth limits.
    Each cycle is represented once, starting at its
    lexicographically smallest node.
    """
    adjacency: dict[str, set[str]] = {
        node: set()
        for node in snapshot.nodes
    }

    for relation in snapshot.relations:
        if relation.relation_type in relation_types:
            adjacency[relation.source].add(relation.target)

    ordered_adjacency = {
        node: tuple(sorted(targets))
        for node, targets in adjacency.items()
    }

    cycles: list[tuple[str, ...]] = []

    for start in sorted(snapshot.nodes):
        path = [start]
        on_path = {start}

        stack = [
            (
                start,
                iter(
                    target
                    for target in ordered_adjacency[start]
                    if target >= start
                ),
            )
        ]

        while stack:
            _, targets = stack[-1]

            try:
                target = next(targets)
            except StopIteration:
                stack.pop()

                removed = path.pop()
                on_path.remove(removed)
                continue

            if target == start:
                cycles.append(tuple(path))
                continue

            if target in on_path:
                continue

            path.append(target)
            on_path.add(target)

            stack.append(
                (
                    target,
                    iter(
                        candidate
                        for candidate in ordered_adjacency[target]
                        if candidate >= start
                    ),
                )
            )

    return tuple(sorted(set(cycles)))


class TopologyGuard:
    """
    Validate structural constraints without interpreting semantics.

    Relational validation and finite-topology validation are
    independent operations. Neither representation is silently
    converted into the other.
    """

    @staticmethod
    def validate_context(
        snapshot: RelationalSnapshot,
        context_nodes: Iterable[str],
    ) -> TopologyReport:
        """
        Check that every context node belongs to the structure.

        Context membership is an explicit set-membership test.
        It does not imply relational connectivity or semantic
        compatibility.
        """
        if not isinstance(snapshot, RelationalSnapshot):
            raise TypeError(
                "snapshot must be a RelationalSnapshot."
            )

        declared = tuple(context_nodes)

        for node in declared:
            _require_node(node)

        if len(declared) != len(set(declared)):
            raise ContextError(
                "Context contains duplicate node identifiers."
            )

        unknown = tuple(
            sorted(set(declared) - snapshot.nodes)
        )

        if not unknown:
            return TopologyReport.success()

        return TopologyReport.failure(
            (
                TopologyIssue(
                    code=IssueCode.UNKNOWN_CONTEXT_NODE,
                    message=(
                        "Context references nodes absent from "
                        "the relational structure."
                    ),
                    nodes=unknown,
                ),
            )
        )

    @staticmethod
    def validate_neighborhood(
        snapshot: RelationalSnapshot,
        node: str,
        expected_neighbors: Iterable[str] | None = None,
    ) -> TopologyReport:
        """
        Validate a node and optionally compare its direct neighborhood.

        The default neighborhood is bidirectional: it is the union
        of incoming and outgoing neighbors. Direction is retained
        in the underlying relational snapshot.
        """
        if not isinstance(snapshot, RelationalSnapshot):
            raise TypeError(
                "snapshot must be a RelationalSnapshot."
            )

        _require_node(node)

        if node not in snapshot.nodes:
            return TopologyReport.failure(
                (
                    TopologyIssue(
                        code=IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
                        message=(
                            "Neighborhood requested for a node "
                            "absent from the structure."
                        ),
                        nodes=(node,),
                    ),
                )
            )

        if expected_neighbors is None:
            return TopologyReport.success()

        expected = tuple(expected_neighbors)

        for neighbor in expected:
            _require_node(neighbor)

        if len(expected) != len(set(expected)):
            raise ContextError(
                "Expected neighborhood contains duplicate nodes."
            )

        expected_set = frozenset(expected)
        actual = snapshot.neighbors(node)

        unknown = tuple(
            sorted(expected_set - snapshot.nodes)
        )

        issues: list[TopologyIssue] = []

        if unknown:
            issues.append(
                TopologyIssue(
                    code=IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
                    message=(
                        "Expected neighborhood contains nodes "
                        "absent from the structure."
                    ),
                    nodes=unknown,
                )
            )

        if expected_set != actual:
            issues.append(
                TopologyIssue(
                    code=IssueCode.NEIGHBORHOOD_MISMATCH,
                    message=(
                        "Expected neighborhood differs from the "
                        "registered direct neighborhood."
                    ),
                    nodes=tuple(sorted(expected_set ^ actual)),
                )
            )

        return TopologyReport.failure(issues)

    @staticmethod
    def validate_finite_topology(
        snapshot: FiniteTopologySnapshot,
    ) -> TopologyReport:
        """
        Verify the finite-topology axioms.

        The family must contain the empty set and universe and
        be closed under binary unions and intersections.
        """
        if not isinstance(snapshot, FiniteTopologySnapshot):
            raise TypeError(
                "snapshot must be a FiniteTopologySnapshot."
            )

        opens = snapshot.open_sets
        universe = snapshot.universe
        empty = frozenset()

        issues: list[TopologyIssue] = []

        if empty not in opens:
            issues.append(
                TopologyIssue(
                    code=IssueCode.INVALID_TOPOLOGY,
                    message="Topology does not contain the empty set.",
                )
            )

        if universe not in opens:
            issues.append(
                TopologyIssue(
                    code=IssueCode.INVALID_TOPOLOGY,
                    message="Topology does not contain the universe.",
                )
            )

        for first, second in combinations(opens, 2):
            if (first | second) not in opens:
                issues.append(
                    TopologyIssue(
                        code=IssueCode.INVALID_TOPOLOGY,
                        message=(
                            "Topology is not closed under binary unions."
                        ),
                    )
                )
                break

        for first, second in combinations(opens, 2):
            if (first & second) not in opens:
                issues.append(
                    TopologyIssue(
                        code=IssueCode.INVALID_TOPOLOGY,
                        message=(
                            "Topology is not closed under binary "
                            "intersections."
                        ),
                    )
                )
                break

        return TopologyReport.failure(issues)

    @staticmethod
    def validate_open_neighborhood(
        snapshot: FiniteTopologySnapshot,
        entity: Hashable,
        neighborhood: Iterable[Hashable],
    ) -> TopologyReport:
        """
        Check that a proposed neighborhood is open and contains entity.

        This does not claim that the neighborhood is minimal.
        """
        if not isinstance(snapshot, FiniteTopologySnapshot):
            raise TypeError(
                "snapshot must be a FiniteTopologySnapshot."
            )

        if entity not in snapshot.universe:
            return TopologyReport.failure(
                (
                    TopologyIssue(
                        code=IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
                        message=(
                            "Neighborhood entity is outside the "
                            "finite topology universe."
                        ),
                    ),
                )
            )

        candidate = frozenset(neighborhood)

        if not candidate <= snapshot.universe:
            return TopologyReport.failure(
                (
                    TopologyIssue(
                        code=IssueCode.UNKNOWN_NEIGHBORHOOD_NODE,
                        message=(
                            "Neighborhood contains entities outside "
                            "the finite topology universe."
                        ),
                    ),
                )
            )

        if entity not in candidate:
            return TopologyReport.failure(
                (
                    TopologyIssue(
                        code=IssueCode.NEIGHBORHOOD_MISMATCH,
                        message=(
                            "Neighborhood does not contain its "
                            "declared entity."
                        ),
                    ),
                )
            )

        if candidate not in snapshot.open_sets:
            return TopologyReport.failure(
                (
                    TopologyIssue(
                        code=IssueCode.INVALID_TOPOLOGY,
                        message=(
                            "Proposed neighborhood is not an open set."
                        ),
                    ),
                )
            )

        return TopologyReport.success()

    @staticmethod
    def validate_derivation_acyclic(
        snapshot: RelationalSnapshot,
        relation_types: Iterable[str],
    ) -> TopologyReport:
        """
        Reject cycles only in explicitly selected derivation relations.

        Ordinary knowledge relations are not examined unless their
        types are included in relation_types.

        An empty relation-type collection selects no edges and
        therefore produces a successful report.
        """
        if not isinstance(snapshot, RelationalSnapshot):
            raise TypeError(
                "snapshot must be a RelationalSnapshot."
            )

        selected = _normalize_relation_types(relation_types)

        if not selected:
            return TopologyReport.success()

        cycles = _find_directed_cycles(snapshot, selected)

        if not cycles:
            return TopologyReport.success()

        issues = tuple(
            TopologyIssue(
                code=IssueCode.DERIVATION_CYCLE,
                message=(
                    "A cycle exists in the explicitly selected "
                    "derivation relation types."
                ),
                nodes=cycle,
            )
            for cycle in cycles
        )

        return TopologyReport.failure(issues)

    @staticmethod
    def inspect_derivation_cycles(
        snapshot: RelationalSnapshot,
        relation_types: Iterable[str],
    ) -> tuple[tuple[str, ...], ...]:
        """
        Return derivation cycles without converting them into errors.

        This is useful for diagnostic or exploratory workflows
        where cycle inspection is desired without enforcement.
        """
        if not isinstance(snapshot, RelationalSnapshot):
            raise TypeError(
                "snapshot must be a RelationalSnapshot."
            )

        selected = _normalize_relation_types(relation_types)

        if not selected:
            return ()

        return _find_directed_cycles(snapshot, selected)
