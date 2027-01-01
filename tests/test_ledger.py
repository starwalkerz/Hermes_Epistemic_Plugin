
"""Tests for the Hermes Epistemic append-only audit ledger."""

import unittest

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from hermes_epistemic.ledger import (
    DuplicateEventError,
    Ledger,
    LedgerError,
    LedgerEvent,
    LedgerIntegrityError,
)


def make_timestamp(seconds: int = 0) -> datetime:
    return datetime(
        2027,
        1,
        1,
        12,
        0,
        seconds,
        tzinfo=timezone.utc,
    )


def make_fingerprint(character: str) -> str:
    return character * 64


def make_ledger() -> Ledger:
    ledger = Ledger()

    ledger.append(
        event_id="event-1",
        timestamp=make_timestamp(),
        operation="observe",
        input_fingerprint=make_fingerprint("a"),
        output_fingerprint=make_fingerprint("b"),
        evidence_refs=("evidence-1",),
        provenance_refs=("provenance-1",),
        metadata={"source": "test"},
    )

    ledger.append(
        event_id="event-2",
        timestamp=make_timestamp(1),
        operation="transform",
        input_fingerprint=make_fingerprint("b"),
        output_fingerprint=make_fingerprint("c"),
        evidence_refs=("evidence-2",),
        provenance_refs=("provenance-2",),
    )

    return ledger


class LedgerAppendTests(unittest.TestCase):

    def test_appends_events_in_sequence_order(self):
        ledger = make_ledger()

        events = ledger.snapshot()

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].sequence, 1)
        self.assertEqual(events[1].sequence, 2)

    def test_first_event_has_no_previous_fingerprint(self):
        ledger = make_ledger()

        first = ledger.snapshot()[0]

        self.assertIsNone(first.previous_fingerprint)

    def test_later_event_references_previous_fingerprint(self):
        ledger = make_ledger()

        first, second = ledger.snapshot()

        self.assertEqual(
            second.previous_fingerprint,
            first.fingerprint,
        )

    def test_rejects_duplicate_event_identifier(self):
        ledger = make_ledger()

        with self.assertRaises(DuplicateEventError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(2),
                operation="another-operation",
            )

    def test_rejects_empty_event_identifier(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="",
                timestamp=make_timestamp(),
                operation="observe",
            )

    def test_rejects_whitespace_event_identifier(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="   ",
                timestamp=make_timestamp(),
                operation="observe",
            )

    def test_rejects_empty_operation(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="",
            )

    def test_rejects_whitespace_operation(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="   ",
            )

    def test_rejects_naive_timestamp(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=datetime(2027, 1, 1),
                operation="observe",
            )

    def test_rejects_non_datetime_timestamp(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp="2027-01-01T12:00:00Z",
                operation="observe",
            )

    def test_normalizes_timestamp_to_utc(self):
        ledger = Ledger()

        local_timestamp = datetime(
            2027,
            1,
            1,
            14,
            0,
            tzinfo=timezone(timedelta(hours=2)),
        )

        event = ledger.append(
            event_id="event-1",
            timestamp=local_timestamp,
            operation="observe",
        )

        self.assertEqual(
            event.timestamp.utcoffset(),
            timedelta(0),
        )

        self.assertEqual(event.timestamp.hour, 12)

    def test_rejects_invalid_input_fingerprint(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                input_fingerprint="not-a-fingerprint",
            )

    def test_rejects_invalid_output_fingerprint(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                output_fingerprint="invalid",
            )

    def test_rejects_uppercase_fingerprint(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                input_fingerprint="A" * 64,
            )

    def test_rejects_duplicate_evidence_references(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                evidence_refs=("evidence-1", "evidence-1"),
            )

    def test_rejects_duplicate_provenance_references(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                provenance_refs=(
                    "provenance-1",
                    "provenance-1",
                ),
            )

    def test_rejects_string_instead_of_reference_sequence(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                evidence_refs="evidence-1",
            )

    def test_rejects_non_sequence_references(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                evidence_refs={"evidence-1"},
            )

    def test_rejects_empty_reference(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                evidence_refs=("",),
            )

    def test_event_metadata_is_immutable_json(self):
        ledger = Ledger()

        metadata = {
            "details": {
                "source": "test",
            },
        }

        event = ledger.append(
            event_id="event-1",
            timestamp=make_timestamp(),
            operation="observe",
            metadata=metadata,
        )

        metadata["details"]["source"] = "changed"

        self.assertEqual(
            event.to_dict()["metadata"]["details"]["source"],
            "test",
        )

    def test_metadata_must_be_a_mapping(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                metadata=["not", "an", "object"],
            )

    def test_metadata_rejects_unsupported_json_values(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                metadata={"unsupported": object()},
            )

    def test_failed_append_does_not_change_ledger(self):
        ledger = make_ledger()

        before = ledger.to_dict()
        before_fingerprint = ledger.fingerprint

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-3",
                timestamp=make_timestamp(2),
                operation="observe",
                input_fingerprint="invalid",
            )

        self.assertEqual(ledger.to_dict(), before)
        self.assertEqual(ledger.fingerprint, before_fingerprint)

    def test_failed_append_does_not_reserve_event_identifier(self):
        ledger = Ledger()

        with self.assertRaises(LedgerError):
            ledger.append(
                event_id="event-1",
                timestamp=make_timestamp(),
                operation="observe",
                input_fingerprint="invalid",
            )

        event = ledger.append(
            event_id="event-1",
            timestamp=make_timestamp(),
            operation="observe",
        )

        self.assertEqual(event.sequence, 1)


class LedgerEventTests(unittest.TestCase):

    def test_event_is_frozen(self):
        event = make_ledger().snapshot()[0]

        with self.assertRaises(FrozenInstanceError):
            event.operation = "modified"

    def test_event_metadata_is_frozen(self):
        event = make_ledger().snapshot()[0]

        with self.assertRaises(TypeError):
            event.metadata["new-field"] = "value"

    def test_event_references_are_tuples(self):
        event = make_ledger().snapshot()[0]

        self.assertIsInstance(event.evidence_refs, tuple)
        self.assertIsInstance(event.provenance_refs, tuple)

    def test_event_creation_is_deterministic(self):
        arguments = {
            "event_id": "event-1",
            "sequence": 1,
            "timestamp": make_timestamp(),
            "operation": "observe",
            "input_fingerprint": None,
            "output_fingerprint": None,
            "evidence_refs": ("evidence-1",),
            "provenance_refs": ("provenance-1",),
            "metadata": {"source": "test"},
            "previous_fingerprint": None,
        }

        first = LedgerEvent.create(**arguments)
        second = LedgerEvent.create(**arguments)

        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_event_rejects_zero_sequence(self):
        with self.assertRaises(LedgerError):
            LedgerEvent.create(
                event_id="event-1",
                sequence=0,
                timestamp=make_timestamp(),
                operation="observe",
                input_fingerprint=None,
                output_fingerprint=None,
                evidence_refs=(),
                provenance_refs=(),
                metadata={},
                previous_fingerprint=None,
            )

    def test_event_rejects_boolean_sequence(self):
        with self.assertRaises(LedgerError):
            LedgerEvent.create(
                event_id="event-1",
                sequence=True,
                timestamp=make_timestamp(),
                operation="observe",
                input_fingerprint=None,
                output_fingerprint=None,
                evidence_refs=(),
                provenance_refs=(),
                metadata={},
                previous_fingerprint=None,
            )

    def test_event_rejects_missing_previous_fingerprint(self):
        with self.assertRaises(LedgerIntegrityError):
            LedgerEvent.create(
                event_id="event-2",
                sequence=2,
                timestamp=make_timestamp(),
                operation="observe",
                input_fingerprint=None,
                output_fingerprint=None,
                evidence_refs=(),
                provenance_refs=(),
                metadata={},
                previous_fingerprint=None,
            )

    def test_event_rejects_previous_fingerprint_on_first_event(self):
        with self.assertRaises(LedgerIntegrityError):
            LedgerEvent.create(
                event_id="event-1",
                sequence=1,
                timestamp=make_timestamp(),
                operation="observe",
                input_fingerprint=None,
                output_fingerprint=None,
                evidence_refs=(),
                provenance_refs=(),
                metadata={},
                previous_fingerprint=make_fingerprint("a"),
            )

    def test_event_rejects_modified_contents(self):
        event = make_ledger().snapshot()[0]
        document = event.to_dict()
        document["operation"] = "modified-operation"

        with self.assertRaises(LedgerIntegrityError):
            LedgerEvent.from_mapping(document)


class LedgerIntegrityTests(unittest.TestCase):

    def test_new_ledger_has_valid_integrity(self):
        self.assertTrue(Ledger().verify_integrity())

    def test_valid_hash_chain_passes_integrity_check(self):
        self.assertTrue(make_ledger().verify_integrity())

    def test_head_fingerprint_matches_last_event(self):
        ledger = make_ledger()

        self.assertEqual(
            ledger.head_fingerprint,
            ledger.snapshot()[-1].fingerprint,
        )

    def test_empty_ledger_has_no_head_fingerprint(self):
        self.assertIsNone(Ledger().head_fingerprint)

    def test_rejects_event_with_modified_contents(self):
        event = make_ledger().snapshot()[0]
        document = event.to_dict()
        document["operation"] = "modified-operation"

        with self.assertRaises(LedgerIntegrityError):
            LedgerEvent.from_mapping(document)

    def test_rejects_event_with_modified_fingerprint(self):
        event = make_ledger().snapshot()[0]
        document = event.to_dict()
        document["fingerprint"] = make_fingerprint("f")

        with self.assertRaises(LedgerIntegrityError):
            LedgerEvent.from_mapping(document)

    def test_rejects_event_with_wrong_sequence(self):
        ledger = make_ledger()
        event = ledger.snapshot()[1]

        with self.assertRaises(LedgerIntegrityError):
            Ledger(
                events=(
                    LedgerEvent.create(
                        event_id=event.event_id,
                        sequence=3,
                        timestamp=event.timestamp,
                        operation=event.operation,
                        input_fingerprint=event.input_fingerprint,
                        output_fingerprint=event.output_fingerprint,
                        evidence_refs=event.evidence_refs,
                        provenance_refs=event.provenance_refs,
                        metadata=event.to_dict()["metadata"],
                        previous_fingerprint=event.previous_fingerprint,
                    ),
                )
            )

    def test_rejects_event_with_wrong_previous_fingerprint(self):
        ledger = Ledger()

        with self.assertRaises(LedgerIntegrityError):
            ledger.append_event(
                LedgerEvent.create(
                    event_id="event-2",
                    sequence=1,
                    timestamp=make_timestamp(),
                    operation="observe",
                    input_fingerprint=None,
                    output_fingerprint=None,
                    evidence_refs=(),
                    provenance_refs=(),
                    metadata={},
                    previous_fingerprint=make_fingerprint("a"),
                )
            )

    def test_rejects_duplicate_event_in_constructor(self):
        event = make_ledger().snapshot()[0]

        with self.assertRaises(DuplicateEventError):
            Ledger(events=(event, event))

    def test_rejects_non_event_in_constructor(self):
        with self.assertRaises(LedgerError):
            Ledger(events=("not-an-event",))

    def test_get_returns_matching_event(self):
        ledger = make_ledger()

        self.assertEqual(
            ledger.get("event-1"),
            ledger.snapshot()[0],
        )

    def test_get_returns_none_for_unknown_event(self):
        ledger = make_ledger()

        self.assertIsNone(ledger.get("unknown-event"))

    def test_contains_identifies_existing_event(self):
        ledger = make_ledger()

        self.assertTrue(ledger.contains("event-1"))
        self.assertFalse(ledger.contains("unknown-event"))

    def test_snapshot_is_a_tuple(self):
        ledger = make_ledger()

        self.assertIsInstance(ledger.snapshot(), tuple)

    def test_snapshot_does_not_allow_replacement(self):
        ledger = make_ledger()
        snapshot = ledger.snapshot()

        with self.assertRaises(TypeError):
            snapshot[0] = snapshot[1]

    def test_appending_does_not_modify_previous_snapshot(self):
        ledger = Ledger()

        ledger.append(
            event_id="event-1",
            timestamp=make_timestamp(),
            operation="observe",
        )

        snapshot = ledger.snapshot()

        ledger.append(
            event_id="event-2",
            timestamp=make_timestamp(1),
            operation="transform",
        )

        self.assertEqual(len(snapshot), 1)
        self.assertEqual(len(ledger.snapshot()), 2)


class LedgerSerializationTests(unittest.TestCase):

    def test_serialization_is_deterministic(self):
        ledger = make_ledger()

        self.assertEqual(
            ledger.canonical_json(),
            ledger.canonical_json(),
        )

    def test_round_trip_preserves_events(self):
        ledger = make_ledger()

        restored = Ledger.from_mapping(ledger.to_dict())

        self.assertEqual(
            restored.to_dict(),
            ledger.to_dict(),
        )

    def test_round_trip_preserves_head_fingerprint(self):
        ledger = make_ledger()

        restored = Ledger.from_mapping(ledger.to_dict())

        self.assertEqual(
            restored.head_fingerprint,
            ledger.head_fingerprint,
        )

    def test_round_trip_preserves_ledger_fingerprint(self):
        ledger = make_ledger()

        restored = Ledger.from_mapping(ledger.to_dict())

        self.assertEqual(
            restored.fingerprint,
            ledger.fingerprint,
        )

    def test_round_trip_preserves_empty_ledger(self):
        ledger = Ledger()

        restored = Ledger.from_mapping(ledger.to_dict())

        self.assertEqual(restored.to_dict(), ledger.to_dict())
        self.assertTrue(restored.verify_integrity())

    def test_rejects_unsupported_schema_version(self):
        with self.assertRaises(LedgerError):
            Ledger.from_mapping(
                {
                    "schema_version": 2,
                    "events": [],
                }
            )

    def test_rejects_boolean_schema_version(self):
        with self.assertRaises(LedgerError):
            Ledger.from_mapping(
                {
                    "schema_version": True,
                    "events": [],
                }
            )

    def test_rejects_non_integer_schema_version(self):
        with self.assertRaises(LedgerError):
            Ledger.from_mapping(
                {
                    "schema_version": "1",
                    "events": [],
                }
            )

    def test_rejects_non_list_events(self):
        with self.assertRaises(LedgerError):
            Ledger.from_mapping(
                {
                    "schema_version": 1,
                    "events": {},
                }
            )

    def test_rejects_missing_document_fields(self):
        with self.assertRaises(LedgerError):
            Ledger.from_mapping(
                {
                    "schema_version": 1,
                }
            )

    def test_rejects_unknown_document_fields(self):
        with self.assertRaises(LedgerError):
            Ledger.from_mapping(
                {
                    "schema_version": 1,
                    "events": [],
                    "unexpected": True,
                }
            )

    def test_rejects_unknown_event_fields(self):
        ledger = make_ledger()
        document = ledger.to_dict()

        document["events"][0]["unexpected"] = True

        with self.assertRaises(LedgerError):
            Ledger.from_mapping(document)

    def test_rejects_missing_event_fingerprint(self):
        ledger = make_ledger()
        document = ledger.to_dict()

        del document["events"][0]["fingerprint"]

        with self.assertRaises(LedgerError):
            Ledger.from_mapping(document)

    def test_rejects_reordered_events(self):
        ledger = make_ledger()
        document = ledger.to_dict()
        document["events"].reverse()

        with self.assertRaises(LedgerIntegrityError):
            Ledger.from_mapping(document)

    def test_rejects_removed_event(self):
        ledger = make_ledger()
        document = ledger.to_dict()
        document["events"].pop(0)

        with self.assertRaises(LedgerIntegrityError):
            Ledger.from_mapping(document)

    def test_rejects_modified_event_metadata(self):
        ledger = make_ledger()
        document = ledger.to_dict()

        document["events"][0]["metadata"]["source"] = "tampered"

        with self.assertRaises(LedgerIntegrityError):
            Ledger.from_mapping(document)

    def test_rejects_modified_event_timestamp(self):
        ledger = make_ledger()
        document = ledger.to_dict()

        document["events"][0]["timestamp"] = (
            "2027-01-01T13:00:00Z"
        )

        with self.assertRaises(LedgerIntegrityError):
            Ledger.from_mapping(document)

    def test_rejects_modified_previous_fingerprint(self):
        ledger = make_ledger()
        document = ledger.to_dict()

        document["events"][1]["previous_fingerprint"] = (
            make_fingerprint("f")
        )

        with self.assertRaises(LedgerIntegrityError):
            Ledger.from_mapping(document)

    def test_rejects_non_mapping_event(self):
        with self.assertRaises(LedgerError):
            Ledger.from_mapping(
                {
                    "schema_version": 1,
                    "events": ["not-an-event"],
                }
            )


class LedgerEpistemicBoundaryTests(unittest.TestCase):

    def test_evidence_references_are_preserved_as_opaque_ids(self):
        ledger = Ledger()

        event = ledger.append(
            event_id="event-1",
            timestamp=make_timestamp(),
            operation="record-observation",
            evidence_refs=("evidence-unverified",),
        )

        self.assertEqual(
            event.evidence_refs,
            ("evidence-unverified",),
        )

    def test_provenance_references_are_preserved_as_opaque_ids(self):
        ledger = Ledger()

        event = ledger.append(
            event_id="event-1",
            timestamp=make_timestamp(),
            operation="record-observation",
            provenance_refs=("provenance-unresolved",),
        )

        self.assertEqual(
            event.provenance_refs,
            ("provenance-unresolved",),
        )

    def test_recording_operation_does_not_create_authority(self):
        ledger = Ledger()

        event = ledger.append(
            event_id="event-1",
            timestamp=make_timestamp(),
            operation="request-sensitive-operation",
        )

        self.assertEqual(
            event.operation,
            "request-sensitive-operation",
        )

        self.assertFalse(
            hasattr(event, "authorized")
        )

        self.assertFalse(
            hasattr(event, "capability")
        )


class LedgerConcurrencyTests(unittest.TestCase):

    def test_concurrent_appends_preserve_sequence_continuity(self):
        ledger = Ledger()
        event_count = 32

        def append_event(index: int) -> str:
            event = ledger.append(
                event_id=f"event-{index}",
                timestamp=make_timestamp(index),
                operation="concurrent-observation",
                metadata={"index": index},
            )

            return event.event_id

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(
                executor.map(
                    append_event,
                    range(event_count),
                )
            )

        events = ledger.snapshot()

        self.assertEqual(len(results), event_count)
        self.assertEqual(len(events), event_count)

        self.assertEqual(
            [event.sequence for event in events],
            list(range(1, event_count + 1)),
        )

        self.assertEqual(
            len({event.event_id for event in events}),
            event_count,
        )

        self.assertTrue(ledger.verify_integrity())

    def test_concurrent_duplicate_appends_only_create_one_event(self):
        ledger = Ledger()

        def append_duplicate() -> str:
            try:
                event = ledger.append(
                    event_id="shared-event",
                    timestamp=make_timestamp(),
                    operation="observe",
                )
                return event.event_id

            except DuplicateEventError:
                return "duplicate"

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(
                executor.map(
                    lambda _: append_duplicate(),
                    range(16),
                )
            )

        self.assertEqual(results.count("shared-event"), 1)
        self.assertEqual(results.count("duplicate"), 15)

        self.assertEqual(len(ledger.snapshot()), 1)
        self.assertTrue(ledger.verify_integrity())


if __name__ == "__main__":
    unittest.main()
