
"""
Deterministic memory traversal journal for Hermes Epistemic.

This module preserves two distinct kinds of information:

1. MemoryTraversal records explicit traversal events performed by the
   integration.
2. PreservedMemoryRoute stores validated route snapshots imported from
   Loci-Memory's optional route journal.

Importing a route does not execute it, reinforce it, or change its usage
metadata. Route replay remains the responsibility of Loci-Memory.

The implementation has no runtime dependency on Loci-Memory.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from typing import Any

from .primitives import (
    FrozenObject,
    canonical_json,
    freeze_json,
    json_fingerprint,
    thaw_json,
)


class MemoryJournalError(ValueError):
    """Base exception for memory journal errors."""


class MemoryRecordError(MemoryJournalError):
    """Raised when a traversal or route record is invalid."""


class DuplicateTraversalError(MemoryJournalError):
    """Raised when a traversal identifier is already present."""


class TraversalOutcome(str, Enum):
    """Outcome of an explicitly recorded memory traversal."""

    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"


def _identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise MemoryRecordError(
            f"{field_name} must be a non-empty string."
        )
    return value


def _optional_identifier(
    value: Any,
    field_name: str,
) -> str | None:
    if value is None:
        return None
    return _identifier(value, field_name)


def _timestamp(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemoryRecordError(
            f"{field_name} must be a finite non-negative number."
        )

    result = float(value)

    if not math.isfinite(result) or result < 0:
        raise MemoryRecordError(
            f"{field_name} must be a finite non-negative number."
        )

    return result


def _datetime(value: Any, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise MemoryRecordError(
            f"{field_name} must be a datetime."
        )

    if value.tzinfo is None or value.utcoffset() is None:
        raise MemoryRecordError(
            f"{field_name} must be timezone-aware."
        )

    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise MemoryRecordError(
            f"{field_name} cannot be normalized to UTC."
        ) from exc


def _datetime_string(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _parse_datetime(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str):
        raise MemoryRecordError(
            f"{field_name} must be an ISO 8601 string."
        )

    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value

    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise MemoryRecordError(
            f"{field_name} is not a valid ISO 8601 timestamp."
        ) from exc

    return _datetime(parsed, field_name)


def _string_sequence(
    value: Any,
    field_name: str,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(
        value, Sequence
    ):
        raise MemoryRecordError(
            f"{field_name} must be a sequence of identifiers."
        )

    return tuple(
        _identifier(item, field_name)
        for item in value
    )


def _optional_text(value: Any, field_name: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise MemoryRecordError(
            f"{field_name} must be a string or None."
        )
    return value


def _metadata(value: Any) -> FrozenObject:
    if value is None:
        value = {}

    if not isinstance(value, Mapping):
        raise MemoryRecordError(
            "metadata must be a mapping."
        )

    try:
        frozen = freeze_json(value)
    except (TypeError, ValueError) as exc:
        raise MemoryRecordError(
            f"metadata contains unsupported JSON data: {exc}"
        ) from exc

    if not isinstance(frozen, Mapping):
        raise MemoryRecordError(
            "metadata must freeze to a JSON object."
        )

    return frozen


def _route_identifier(
    start_id: str,
    target_id: str,
    relation_ids: tuple[str, ...],
) -> str:
    """
    Derive the Loci-Memory route identifier.

    This deliberately reproduces the source route-journal algorithm:
    SHA-256 over compact UTF-8 JSON containing
    [start_id, target_id, relation_ids].
    """
    payload = json.dumps(
        [start_id, target_id, list(relation_ids)],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class MemoryTraversal:
    """An explicit memory traversal event recorded by the bridge."""

    traversal_id: str
    timestamp: datetime
    outcome: TraversalOutcome
    record_ids: tuple[str, ...] = ()
    relation_ids: tuple[str, ...] = ()
    route_id: str | None = None
    start_id: str | None = None
    target_id: str | None = None
    rationale: str | None = None
    error: str | None = None
    metadata: FrozenObject | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _identifier(self.traversal_id, "traversal_id")

        object.__setattr__(
            self,
            "timestamp",
            _datetime(self.timestamp, "timestamp"),
        )

        if not isinstance(self.outcome, TraversalOutcome):
            try:
                object.__setattr__(
                    self,
                    "outcome",
                    TraversalOutcome(self.outcome),
                )
            except (TypeError, ValueError) as exc:
                raise MemoryRecordError(
                    "outcome must be a valid TraversalOutcome."
                ) from exc

        records = _string_sequence(self.record_ids, "record_id")
        relations = _string_sequence(self.relation_ids, "relation_id")

        object.__setattr__(self, "record_ids", records)
        object.__setattr__(self, "relation_ids", relations)

        object.__setattr__(
            self,
            "route_id",
            _optional_identifier(self.route_id, "route_id"),
        )
        object.__setattr__(
            self,
            "start_id",
            _optional_identifier(self.start_id, "start_id"),
        )
        object.__setattr__(
            self,
            "target_id",
            _optional_identifier(self.target_id, "target_id"),
        )

        object.__setattr__(
            self,
            "rationale",
            _optional_text(self.rationale, "rationale"),
        )
        object.__setattr__(
            self,
            "error",
            _optional_text(self.error, "error"),
        )
        object.__setattr__(
            self,
            "metadata",
            _metadata(self.metadata),
        )

        if self.outcome is TraversalOutcome.SUCCESS and self.error:
            raise MemoryRecordError(
                "A successful traversal cannot contain an error."
            )

        if self.outcome is TraversalOutcome.FAILURE:
            if records or relations:
                raise MemoryRecordError(
                    "A failed traversal cannot claim traversed records "
                    "or relations. Use PARTIAL when traversal occurred."
                )

        if self.outcome is TraversalOutcome.PARTIAL:
            if not records and not relations:
                raise MemoryRecordError(
                    "A partial traversal must contain traversal evidence."
                )

        if records and self.start_id is not None:
            if records[0] != self.start_id:
                raise MemoryRecordError(
                    "The first record does not match start_id."
                )

        if records and self.target_id is not None:
            if records[-1] != self.target_id:
                raise MemoryRecordError(
                    "The final record does not match target_id."
                )

        if relations and records:
            if len(relations) != len(records) - 1:
                raise MemoryRecordError(
                    "A complete record sequence requires exactly one "
                    "relation per transition."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "traversal_id": self.traversal_id,
            "timestamp": _datetime_string(self.timestamp),
            "outcome": self.outcome.value,
            "record_ids": list(self.record_ids),
            "relation_ids": list(self.relation_ids),
            "route_id": self.route_id,
            "start_id": self.start_id,
            "target_id": self.target_id,
            "rationale": self.rationale,
            "error": self.error,
            "metadata": thaw_json(self.metadata),
        }

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
    ) -> MemoryTraversal:
        if not isinstance(value, Mapping):
            raise MemoryRecordError(
                "Traversal document must be a mapping."
            )

        try:
            return cls(
                traversal_id=value["traversal_id"],
                timestamp=_parse_datetime(
                    value["timestamp"],
                    "timestamp",
                ),
                outcome=TraversalOutcome(value["outcome"]),
                record_ids=_string_sequence(
                    value.get("record_ids", ()),
                    "record_id",
                ),
                relation_ids=_string_sequence(
                    value.get("relation_ids", ()),
                    "relation_id",
                ),
                route_id=value.get("route_id"),
                start_id=value.get("start_id"),
                target_id=value.get("target_id"),
                rationale=value.get("rationale"),
                error=value.get("error"),
                metadata=value.get("metadata", {}),
            )
        except KeyError as exc:
            raise MemoryRecordError(
                f"Missing traversal field: {exc.args[0]}"
            ) from exc

    @property
    def fingerprint(self) -> str:
        return json_fingerprint(self.to_dict())


@dataclass(frozen=True)
class PreservedMemoryRoute:
    """
    Immutable snapshot of a Loci-Memory route-journal entry.

    Field names and value representations match Loci-Memory's
    JournalEntry schema version 1.

    Timestamps are Unix seconds, not datetime objects.
    """

    route_id: str
    target_id: str
    start_id: str
    record_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]
    rationale: str
    created_at: float
    last_used: float
    use_count: int = 0

    def __post_init__(self) -> None:
        route_id = _identifier(self.route_id, "route_id")
        target_id = _identifier(self.target_id, "target_id")
        start_id = _identifier(self.start_id, "start_id")

        records = _string_sequence(self.record_ids, "record_id")
        relations = _string_sequence(self.relation_ids, "relation_id")

        if len(records) < 2:
            raise MemoryRecordError(
                "A preserved route must contain at least two records."
            )

        if len(relations) != len(records) - 1:
            raise MemoryRecordError(
                "A route must contain exactly one relation per "
                "record transition."
            )

        if records[0] != start_id:
            raise MemoryRecordError(
                "The first record must match start_id."
            )

        if records[-1] != target_id:
            raise MemoryRecordError(
                "The final record must match target_id."
            )

        if not isinstance(self.rationale, str):
            raise MemoryRecordError(
                "rationale must be a string."
            )

        created_at = _timestamp(self.created_at, "created_at")
        last_used = _timestamp(self.last_used, "last_used")

        if (
            isinstance(self.use_count, bool)
            or not isinstance(self.use_count, int)
            or self.use_count < 0
        ):
            raise MemoryRecordError(
                "use_count must be a non-negative integer."
            )

        expected_id = _route_identifier(
            start_id,
            target_id,
            relations,
        )

        if route_id != expected_id:
            raise MemoryRecordError(
                "route_id does not match the Loci-Memory route identity."
            )

        object.__setattr__(self, "route_id", route_id)
        object.__setattr__(self, "target_id", target_id)
        object.__setattr__(self, "start_id", start_id)
        object.__setattr__(self, "record_ids", records)
        object.__setattr__(self, "relation_ids", relations)
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "last_used", last_used)

    def to_dict(self) -> dict[str, Any]:
        """Return the Loci-Memory schema version 1 entry representation."""
        return {
            "route_id": self.route_id,
            "target_id": self.target_id,
            "start_id": self.start_id,
            "record_ids": list(self.record_ids),
            "relation_ids": list(self.relation_ids),
            "rationale": self.rationale,
            "created_at": self.created_at,
            "last_used": self.last_used,
            "use_count": self.use_count,
        }

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
    ) -> PreservedMemoryRoute:
        """Import one Loci-Memory JournalEntry mapping."""
        if not isinstance(value, Mapping):
            raise MemoryRecordError(
                "Loci-Memory route entry must be a mapping."
            )

        try:
            return cls(
                route_id=value["route_id"],
                target_id=value["target_id"],
                start_id=value["start_id"],
                record_ids=_string_sequence(
                    value["record_ids"],
                    "record_id",
                ),
                relation_ids=_string_sequence(
                    value["relation_ids"],
                    "relation_id",
                ),
                rationale=value.get("rationale", ""),
                created_at=value["created_at"],
                last_used=value["last_used"],
                use_count=value.get("use_count", 0),
            )
        except KeyError as exc:
            raise MemoryRecordError(
                f"Missing Loci-Memory route field: {exc.args[0]}"
            ) from exc

    @classmethod
    def from_journal_document(
        cls,
        value: Mapping[str, Any],
    ) -> tuple[PreservedMemoryRoute, ...]:
        """Import entries from a Loci-Memory journal document."""
        if not isinstance(value, Mapping):
            raise MemoryRecordError(
                "Loci-Memory journal document must be a mapping."
            )

        if value.get("schema_version") != 1:
            raise MemoryRecordError(
                "Unsupported Loci-Memory route journal schema version."
            )

        entries = value.get("entries")

        if not isinstance(entries, list):
            raise MemoryRecordError(
                "Loci-Memory journal entries must be a list."
            )

        routes = tuple(
            cls.from_mapping(entry)
            for entry in entries
        )

        identifiers = [route.route_id for route in routes]

        if len(identifiers) != len(set(identifiers)):
            raise MemoryRecordError(
                "Loci-Memory journal contains duplicate route identifiers."
            )

        return routes

    @property
    def fingerprint(self) -> str:
        return json_fingerprint(self.to_dict())


class MemoryJournal:
    """
    Thread-safe in-memory journal of traversal events and route snapshots.

    Traversal events are append-only. Preserved routes are imported snapshots
    and are not modified by this class.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        traversals: Sequence[MemoryTraversal] = (),
        routes: Sequence[PreservedMemoryRoute] = (),
    ) -> None:
        self._lock = RLock()
        self._traversals: list[MemoryTraversal] = []
        self._traversal_ids: set[str] = set()
        self._routes: dict[str, PreservedMemoryRoute] = {}

        for traversal in traversals:
            self.append(traversal)

        for route in routes:
            self.add_route(route)

    def append(self, traversal: MemoryTraversal) -> None:
        """Append a traversal event without replacing earlier events."""
        if not isinstance(traversal, MemoryTraversal):
            raise MemoryRecordError(
                "traversal must be a MemoryTraversal."
            )

        with self._lock:
            if traversal.traversal_id in self._traversal_ids:
                raise DuplicateTraversalError(
                    f"Duplicate traversal identifier: "
                    f"{traversal.traversal_id}"
                )

            self._traversals.append(traversal)
            self._traversal_ids.add(traversal.traversal_id)

    def add_route(self, route: PreservedMemoryRoute) -> None:
        """Add a validated route snapshot without replaying it."""
        if not isinstance(route, PreservedMemoryRoute):
            raise MemoryRecordError(
                "route must be a PreservedMemoryRoute."
            )

        with self._lock:
            if route.route_id in self._routes:
                raise MemoryJournalError(
                    f"Duplicate route identifier: {route.route_id}"
                )

            self._routes[route.route_id] = route

    def import_loci_journal(
        self,
        value: Mapping[str, Any],
    ) -> tuple[PreservedMemoryRoute, ...]:
        """Import a complete Loci-Memory route journal document."""
        routes = PreservedMemoryRoute.from_journal_document(value)

        with self._lock:
            duplicates = [
                route.route_id
                for route in routes
                if route.route_id in self._routes
            ]

            if duplicates:
                raise MemoryJournalError(
                    "Route journal import contains already-known "
                    f"route identifiers: {duplicates!r}"
                )

            for route in routes:
                self._routes[route.route_id] = route

        return routes

    def get(self, traversal_id: str) -> MemoryTraversal | None:
        """Return a traversal by its identifier."""
        _identifier(traversal_id, "traversal_id")

        with self._lock:
            for traversal in self._traversals:
                if traversal.traversal_id == traversal_id:
                    return traversal

        return None

    def contains(self, traversal_id: str) -> bool:
        _identifier(traversal_id, "traversal_id")

        with self._lock:
            return traversal_id in self._traversal_ids

    def get_route(self, route_id: str) -> PreservedMemoryRoute | None:
        _identifier(route_id, "route_id")

        with self._lock:
            return self._routes.get(route_id)

    def snapshot(self) -> tuple[MemoryTraversal, ...]:
        with self._lock:
            return tuple(self._traversals)

    def routes(self) -> tuple[PreservedMemoryRoute, ...]:
        with self._lock:
            return tuple(
                self._routes[key]
                for key in sorted(self._routes)
            )

    def by_route(self, route_id: str) -> tuple[MemoryTraversal, ...]:
        _identifier(route_id, "route_id")

        with self._lock:
            return tuple(
                traversal
                for traversal in self._traversals
                if traversal.route_id == route_id
            )

    def by_record(self, record_id: str) -> tuple[MemoryTraversal, ...]:
        _identifier(record_id, "record_id")

        with self._lock:
            return tuple(
                traversal
                for traversal in self._traversals
                if record_id in traversal.record_ids
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the bridge journal deterministically."""
        with self._lock:
            traversals = [
                traversal.to_dict()
                for traversal in self._traversals
            ]

            routes = [
                self._routes[key].to_dict()
                for key in sorted(self._routes)
            ]

        return {
            "schema_version": self.SCHEMA_VERSION,
            "traversals": traversals,
            "routes": routes,
        }

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
    ) -> MemoryJournal:
        if not isinstance(value, Mapping):
            raise MemoryJournalError(
                "Memory journal document must be a mapping."
            )

        if value.get("schema_version") != cls.SCHEMA_VERSION:
            raise MemoryJournalError(
                "Unsupported Hermes memory journal schema version."
            )

        raw_traversals = value.get("traversals", [])
        raw_routes = value.get("routes", [])

        if not isinstance(raw_traversals, list):
            raise MemoryJournalError(
                "traversals must be a list."
            )

        if not isinstance(raw_routes, list):
            raise MemoryJournalError(
                "routes must be a list."
            )

        traversals = tuple(
            MemoryTraversal.from_mapping(item)
            for item in raw_traversals
        )

        routes = tuple(
            PreservedMemoryRoute.from_mapping(item)
            for item in raw_routes
        )

        return cls(
            traversals=traversals,
            routes=routes,
        )

    @property
    def fingerprint(self) -> str:
        return json_fingerprint(self.to_dict())

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())
