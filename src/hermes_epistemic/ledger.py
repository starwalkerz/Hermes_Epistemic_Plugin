
"""
Append-only epistemic audit ledger for Hermes Epistemic.

The ledger records bridge operations and their declared inputs,
outputs, evidence references, and provenance references.

It provides:
- Immutable event records.
- Explicit append ordering through sequence numbers.
- Duplicate event identifier rejection.
- Canonical JSON serialization and SHA-256 fingerprints.
- A hash chain linking each event to its predecessor.
- Integrity verification during import and on demand.

The ledger is an audit structure. It does not resolve references,
establish the truth of evidence, authorize operations, or confer
execution capabilities.

Timestamps are supplied by the caller. The ledger does not read
the system clock.

No external runtime dependencies are required.
"""

from __future__ import annotations

import re

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Any

from .primitives import (
    FrozenObject,
    canonical_json,
    freeze_json,
    json_fingerprint,
    thaw_json,
)


class LedgerError(ValueError):
    """Base exception for ledger errors."""


class DuplicateEventError(LedgerError):
    """Raised when an event identifier already exists."""


class LedgerIntegrityError(LedgerError):
    """Raised when a ledger event or hash chain is invalid."""


_FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_EVENT_FIELDS = frozenset({
    "event_id",
    "sequence",
    "timestamp",
    "operation",
    "input_fingerprint",
    "output_fingerprint",
    "evidence_refs",
    "provenance_refs",
    "metadata",
    "previous_fingerprint",
    "fingerprint",
})


def _identifier(value: Any, field_name: str) -> str:
    """Validate a non-empty string identifier."""

    if (
        not isinstance(value, str)
        or not value.strip()
    ):
        raise LedgerError(
            f"{field_name} must be a non-empty string."
        )

    return value


def _sequence_number(value: Any) -> int:
    """Validate a positive event sequence number."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise LedgerError(
            "sequence must be a positive integer."
        )

    return value


def _optional_fingerprint(
    value: Any,
    field_name: str,
) -> str | None:
    """Validate an optional lowercase SHA-256 fingerprint."""

    if value is None:
        return None

    if (
        not isinstance(value, str)
        or _FINGERPRINT_PATTERN.fullmatch(value) is None
    ):
        raise LedgerError(
            f"{field_name} must be a lowercase SHA-256 fingerprint "
            "or None."
        )

    return value


def _references(
    value: Any,
    field_name: str,
) -> tuple[str, ...]:
    """Normalize a sequence of unique string references."""

    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
    ):
        raise LedgerError(
            f"{field_name} must be a sequence of string references."
        )

    references = tuple(
        _identifier(reference, field_name)
        for reference in value
    )

    if len(references) != len(set(references)):
        raise LedgerError(
            f"{field_name} must not contain duplicate references."
        )

    return references


def _normalize_timestamp(value: Any) -> datetime:
    """
    Normalize an aware datetime to UTC.

    Failures from custom timezone implementations are converted
    into LedgerError.
    """

    if not isinstance(value, datetime):
        raise LedgerError(
            "timestamp must be a datetime."
        )

    try:
        if value.tzinfo is None:
            raise LedgerError(
                "timestamp must be timezone-aware."
            )

        offset = value.utcoffset()

        if offset is None:
            raise LedgerError(
                "timestamp must be timezone-aware."
            )

        return value.astimezone(timezone.utc)

    except LedgerError:
        raise

    except Exception as exc:
        raise LedgerError(
            "timestamp cannot be normalized to UTC."
        ) from exc


def _timestamp_string(value: datetime) -> str:
    """Return a canonical UTC timestamp string."""

    return value.isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: Any) -> datetime:
    """Parse and normalize a serialized ISO 8601 timestamp."""

    if not isinstance(value, str):
        raise LedgerError(
            "Serialized timestamp must be an ISO 8601 string."
        )

    normalized = (
        value[:-1] + "+00:00"
        if value.endswith("Z")
        else value
    )

    try:
        parsed = datetime.fromisoformat(normalized)
    except (ValueError, OverflowError) as exc:
        raise LedgerError(
            "Serialized timestamp is not valid ISO 8601."
        ) from exc

    return _normalize_timestamp(parsed)


def _metadata(value: Any) -> FrozenObject:
    """
    Normalize metadata into an immutable JSON object.

    Metadata is restricted to JSON-compatible values.
    """

    if value is None:
        value = {}

    if not isinstance(value, Mapping):
        raise LedgerError(
            "metadata must be a mapping."
        )

    try:
        frozen = freeze_json(value)
    except Exception as exc:
        raise LedgerError(
            f"metadata contains unsupported JSON data: {exc}"
        ) from exc

    if not isinstance(frozen, Mapping):
        raise LedgerError(
            "metadata must freeze to a JSON object."
        )

    return frozen


def _event_payload(
    *,
    event_id: Any,
    sequence: Any,
    timestamp: Any,
    operation: Any,
    input_fingerprint: Any,
    output_fingerprint: Any,
    evidence_refs: Any,
    provenance_refs: Any,
    metadata: Any,
    previous_fingerprint: Any,
) -> dict[str, Any]:
    """
    Construct a fully validated normalized event payload.

    This function is shared by event construction and fingerprint
    verification to avoid differences between their representations.
    """

    normalized_id = _identifier(
        event_id,
        "event_id",
    )

    normalized_sequence = _sequence_number(sequence)

    normalized_timestamp = _normalize_timestamp(
        timestamp
    )

    normalized_operation = _identifier(
        operation,
        "operation",
    )

    normalized_input = _optional_fingerprint(
        input_fingerprint,
        "input_fingerprint",
    )

    normalized_output = _optional_fingerprint(
        output_fingerprint,
        "output_fingerprint",
    )

    normalized_evidence = _references(
        evidence_refs,
        "evidence_refs",
    )

    normalized_provenance = _references(
        provenance_refs,
        "provenance_refs",
    )

    normalized_metadata = _metadata(metadata)

    normalized_previous = _optional_fingerprint(
        previous_fingerprint,
        "previous_fingerprint",
    )

    if normalized_sequence == 1 and normalized_previous is not None:
        raise LedgerIntegrityError(
            "The first event cannot have a previous fingerprint."
        )

    if normalized_sequence > 1 and normalized_previous is None:
        raise LedgerIntegrityError(
            "A non-initial event requires a previous fingerprint."
        )

    return {
        "event_id": normalized_id,
        "sequence": normalized_sequence,
        "timestamp": _timestamp_string(normalized_timestamp),
        "operation": normalized_operation,
        "input_fingerprint": normalized_input,
        "output_fingerprint": normalized_output,
        "evidence_refs": list(normalized_evidence),
        "provenance_refs": list(normalized_provenance),
        "metadata": thaw_json(normalized_metadata),
        "previous_fingerprint": normalized_previous,
    }


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    """Immutable record of one bridge operation."""

    event_id: str
    sequence: int
    timestamp: datetime
    operation: str
    input_fingerprint: str | None
    output_fingerprint: str | None
    evidence_refs: tuple[str, ...]
    provenance_refs: tuple[str, ...]
    metadata: FrozenObject | Mapping[str, Any]
    previous_fingerprint: str | None
    fingerprint: str

    def __post_init__(self) -> None:
        payload = _event_payload(
            event_id=self.event_id,
            sequence=self.sequence,
            timestamp=self.timestamp,
            operation=self.operation,
            input_fingerprint=self.input_fingerprint,
            output_fingerprint=self.output_fingerprint,
            evidence_refs=self.evidence_refs,
            provenance_refs=self.provenance_refs,
            metadata=self.metadata,
            previous_fingerprint=self.previous_fingerprint,
        )

        _optional_fingerprint(
            self.fingerprint,
            "fingerprint",
        )

        expected = json_fingerprint(payload)

        if self.fingerprint != expected:
            raise LedgerIntegrityError(
                "Event fingerprint does not match its contents."
            )

        object.__setattr__(
            self,
            "event_id",
            payload["event_id"],
        )

        object.__setattr__(
            self,
            "sequence",
            payload["sequence"],
        )

        object.__setattr__(
            self,
            "timestamp",
            _parse_timestamp(payload["timestamp"]),
        )

        object.__setattr__(
            self,
            "operation",
            payload["operation"],
        )

        object.__setattr__(
            self,
            "input_fingerprint",
            payload["input_fingerprint"],
        )

        object.__setattr__(
            self,
            "output_fingerprint",
            payload["output_fingerprint"],
        )

        object.__setattr__(
            self,
            "evidence_refs",
            tuple(payload["evidence_refs"]),
        )

        object.__setattr__(
            self,
            "provenance_refs",
            tuple(payload["provenance_refs"]),
        )

        object.__setattr__(
            self,
            "metadata",
            _metadata(payload["metadata"]),
        )

        object.__setattr__(
            self,
            "previous_fingerprint",
            payload["previous_fingerprint"],
        )

    def _payload(self) -> dict[str, Any]:
        """Return normalized event contents covered by the fingerprint."""

        return _event_payload(
            event_id=self.event_id,
            sequence=self.sequence,
            timestamp=self.timestamp,
            operation=self.operation,
            input_fingerprint=self.input_fingerprint,
            output_fingerprint=self.output_fingerprint,
            evidence_refs=self.evidence_refs,
            provenance_refs=self.provenance_refs,
            metadata=self.metadata,
            previous_fingerprint=self.previous_fingerprint,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the event, including its integrity fingerprint."""

        result = self._payload()
        result["fingerprint"] = self.fingerprint
        return result

    @classmethod
    def create(
        cls,
        *,
        event_id: str,
        sequence: int,
        timestamp: datetime,
        operation: str,
        input_fingerprint: str | None,
        output_fingerprint: str | None,
        evidence_refs: Sequence[str],
        provenance_refs: Sequence[str],
        metadata: Mapping[str, Any] | None,
        previous_fingerprint: str | None,
    ) -> LedgerEvent:
        """Create a validated event and calculate its fingerprint."""

        payload = _event_payload(
            event_id=event_id,
            sequence=sequence,
            timestamp=timestamp,
            operation=operation,
            input_fingerprint=input_fingerprint,
            output_fingerprint=output_fingerprint,
            evidence_refs=evidence_refs,
            provenance_refs=provenance_refs,
            metadata=metadata,
            previous_fingerprint=previous_fingerprint,
        )

        fingerprint = json_fingerprint(payload)

        return cls(
            event_id=payload["event_id"],
            sequence=payload["sequence"],
            timestamp=_parse_timestamp(payload["timestamp"]),
            operation=payload["operation"],
            input_fingerprint=payload["input_fingerprint"],
            output_fingerprint=payload["output_fingerprint"],
            evidence_refs=tuple(payload["evidence_refs"]),
            provenance_refs=tuple(payload["provenance_refs"]),
            metadata=_metadata(payload["metadata"]),
            previous_fingerprint=payload["previous_fingerprint"],
            fingerprint=fingerprint,
        )

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
    ) -> LedgerEvent:
        """Restore an event and verify its content fingerprint."""

        if not isinstance(value, Mapping):
            raise LedgerError(
                "Ledger event document must be a mapping."
            )

        unknown = set(value) - _EVENT_FIELDS

        if unknown:
            raise LedgerError(
                f"Unknown ledger event fields: {sorted(unknown, key=str)!r}"
            )

        required = (
            "event_id",
            "sequence",
            "timestamp",
            "operation",
            "fingerprint",
        )

        missing = [
            field
            for field in required
            if field not in value
        ]

        if missing:
            raise LedgerError(
                f"Missing ledger event fields: {missing!r}"
            )

        try:
            return cls(
                event_id=value["event_id"],
                sequence=value["sequence"],
                timestamp=_parse_timestamp(value["timestamp"]),
                operation=value["operation"],
                input_fingerprint=value.get("input_fingerprint"),
                output_fingerprint=value.get("output_fingerprint"),
                evidence_refs=_references(
                    value.get("evidence_refs", ()),
                    "evidence_refs",
                ),
                provenance_refs=_references(
                    value.get("provenance_refs", ()),
                    "provenance_refs",
                ),
                metadata=value.get("metadata", {}),
                previous_fingerprint=value.get(
                    "previous_fingerprint"
                ),
                fingerprint=value["fingerprint"],
            )

        except LedgerError:
            raise

        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerError(
                "Unable to restore ledger event."
            ) from exc


class Ledger:
    """
    Append-only in-memory audit ledger.

    Events are ordered by append sequence. Each event commits to the
    preceding event fingerprint, making modification, reordering, or
    removal detectable during integrity verification.

    The ledger records claims about operations. It does not authorize
    them or establish that they succeeded.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        events: Sequence[LedgerEvent] = (),
    ) -> None:
        if isinstance(events, (str, bytes)):
            raise LedgerError(
                "events must be a sequence of LedgerEvent instances."
            )

        self._lock = RLock()
        self._events: list[LedgerEvent] = []
        self._event_ids: set[str] = set()

        try:
            initial_events = tuple(events)
        except TypeError as exc:
            raise LedgerError(
                "events must be iterable."
            ) from exc

        for event in initial_events:
            self.append_event(event)

    def append(
        self,
        *,
        event_id: str,
        timestamp: datetime,
        operation: str,
        input_fingerprint: str | None = None,
        output_fingerprint: str | None = None,
        evidence_refs: Sequence[str] = (),
        provenance_refs: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> LedgerEvent:
        """
        Append a new event.

        The caller supplies the timestamp and fingerprints. The ledger
        does not execute the operation or calculate fingerprints of
        external inputs or outputs on the caller's behalf.
        """

        event_id = _identifier(
            event_id,
            "event_id",
        )

        with self._lock:
            if event_id in self._event_ids:
                raise DuplicateEventError(
                    f"Duplicate event identifier: {event_id}"
                )

            sequence = len(self._events) + 1

            previous = (
                self._events[-1].fingerprint
                if self._events
                else None
            )

            event = LedgerEvent.create(
                event_id=event_id,
                sequence=sequence,
                timestamp=timestamp,
                operation=operation,
                input_fingerprint=input_fingerprint,
                output_fingerprint=output_fingerprint,
                evidence_refs=evidence_refs,
                provenance_refs=provenance_refs,
                metadata=metadata,
                previous_fingerprint=previous,
            )

            self._events.append(event)
            self._event_ids.add(event.event_id)

            return event

    def append_event(self, event: LedgerEvent) -> None:
        """Append a preconstructed event after validating chain position."""

        if not isinstance(event, LedgerEvent):
            raise LedgerError(
                "event must be a LedgerEvent."
            )

        with self._lock:
            if event.event_id in self._event_ids:
                raise DuplicateEventError(
                    f"Duplicate event identifier: {event.event_id}"
                )

            expected_sequence = len(self._events) + 1

            expected_previous = (
                self._events[-1].fingerprint
                if self._events
                else None
            )

            if event.sequence != expected_sequence:
                raise LedgerIntegrityError(
                    "Event sequence does not match the next ledger position."
                )

            if event.previous_fingerprint != expected_previous:
                raise LedgerIntegrityError(
                    "Event does not reference the current ledger head."
                )

            self._events.append(event)
            self._event_ids.add(event.event_id)

    def get(self, event_id: str) -> LedgerEvent | None:
        """Retrieve an event by identifier."""

        event_id = _identifier(
            event_id,
            "event_id",
        )

        with self._lock:
            for event in self._events:
                if event.event_id == event_id:
                    return event

        return None

    def contains(self, event_id: str) -> bool:
        """Return whether an event identifier exists."""

        event_id = _identifier(
            event_id,
            "event_id",
        )

        with self._lock:
            return event_id in self._event_ids

    def snapshot(self) -> tuple[LedgerEvent, ...]:
        """Return an immutable snapshot in append order."""

        with self._lock:
            return tuple(self._events)

    def verify_integrity(self) -> bool:
        """
        Verify sequence continuity, uniqueness, event fingerprints,
        and hash-chain consistency.
        """

        with self._lock:
            previous: str | None = None
            identifiers: set[str] = set()

            for expected_sequence, event in enumerate(
                self._events,
                start=1,
            ):
                if not isinstance(event, LedgerEvent):
                    raise LedgerIntegrityError(
                        "Ledger contains an invalid event."
                    )

                if event.sequence != expected_sequence:
                    raise LedgerIntegrityError(
                        "Ledger sequence is not contiguous."
                    )

                if event.event_id in identifiers:
                    raise LedgerIntegrityError(
                        "Ledger contains duplicate event identifiers."
                    )

                if event.previous_fingerprint != previous:
                    raise LedgerIntegrityError(
                        "Ledger hash chain is broken."
                    )

                try:
                    expected_fingerprint = json_fingerprint(
                        event._payload()
                    )
                except Exception as exc:
                    raise LedgerIntegrityError(
                        "Unable to verify event contents."
                    ) from exc

                if event.fingerprint != expected_fingerprint:
                    raise LedgerIntegrityError(
                        "Ledger event fingerprint is invalid."
                    )

                identifiers.add(event.event_id)
                previous = event.fingerprint

            if identifiers != self._event_ids:
                raise LedgerIntegrityError(
                    "Ledger event index does not match its event records."
                )

        return True

    def to_dict(self) -> dict[str, Any]:
        """Return the complete ledger document."""

        with self._lock:
            events = [
                event.to_dict()
                for event in self._events
            ]

        return {
            "schema_version": self.SCHEMA_VERSION,
            "events": events,
        }

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
    ) -> Ledger:
        """Restore a ledger and verify its complete hash chain."""

        if not isinstance(value, Mapping):
            raise LedgerError(
                "Ledger document must be a mapping."
            )

        if set(value) != {"schema_version", "events"}:
            raise LedgerError(
                "Ledger document contains missing or unknown fields."
            )

        version = value["schema_version"]

        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != cls.SCHEMA_VERSION
        ):
            raise LedgerError(
                "Unsupported ledger schema version."
            )

        raw_events = value["events"]

        if not isinstance(raw_events, list):
            raise LedgerError(
                "Ledger events must be a list."
            )

        events = tuple(
            LedgerEvent.from_mapping(item)
            for item in raw_events
        )

        ledger = cls(events=events)
        ledger.verify_integrity()

        return ledger

    def canonical_json(self) -> str:
        """Return deterministic JSON serialization of the ledger."""

        return canonical_json(
            self.to_dict()
        )

    @property
    def fingerprint(self) -> str:
        """Return a SHA-256 fingerprint of the complete ledger."""

        return json_fingerprint(
            self.to_dict()
        )

    @property
    def head_fingerprint(self) -> str | None:
        """Return the latest event fingerprint, if present."""

        with self._lock:
            if not self._events:
                return None

            return self._events[-1].fingerprint
