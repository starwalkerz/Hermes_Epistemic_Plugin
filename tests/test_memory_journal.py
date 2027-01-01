"""Tests for deterministic Hermes Epistemic memory journaling."""

import hashlib
import json
import unittest

from datetime import datetime, timedelta, timezone

from hermes_epistemic.memory_journal import (
    DuplicateTraversalError,
    MemoryJournal,
    MemoryJournalError,
    MemoryRecordError,
    MemoryTraversal,
    PreservedMemoryRoute,
    TraversalOutcome,
)


def make_route_entry():
    start_id = "record-a"
    target_id = "record-c"
    relation_ids = ["relation-ab", "relation-bc"]

    payload = json.dumps(
        [start_id, target_id, relation_ids],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    route_id = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return {
        "route_id": route_id,
        "target_id": target_id,
        "start_id": start_id,
        "record_ids": [
            "record-a",
            "record-b",
            "record-c",
        ],
        "relation_ids": relation_ids,
        "rationale": "A preserved test route.",
        "created_at": 1_800_000_000.0,
        "last_used": 1_800_000_100.0,
        "use_count": 3,
    }


def make_traversal(
    traversal_id="traversal-1",
    outcome=TraversalOutcome.SUCCESS,
    record_ids=("record-a", "record-b", "record-c"),
    relation_ids=("relation-ab", "relation-bc"),
    **overrides,
):
    values = {
        "traversal_id": traversal_id,
        "timestamp": datetime(
            2027, 1, 1, 12, 0, tzinfo=timezone.utc
        ),
        "outcome": outcome,
        "record_ids": record_ids,
        "relation_ids": relation_ids,
        "route_id": "route-1",
        "start_id": "record-a",
        "target_id": "record-c",
        "rationale": "Test traversal.",
        "error": None,
        "metadata": {"source": "test"},
    }
    values.update(overrides)
    return MemoryTraversal(**values)


class MemoryTraversalTests(unittest.TestCase):

    def test_creates_successful_traversal(self):
        traversal = make_traversal()

        self.assertEqual(
            traversal.outcome,
            TraversalOutcome.SUCCESS,
        )
        self.assertEqual(
            traversal.record_ids,
            ("record-a", "record-b", "record-c"),
        )
        self.assertEqual(
            traversal.relation_ids,
            ("relation-ab", "relation-bc"),
        )

    def test_normalizes_timestamp_to_utc(self):
        timestamp = datetime(
            2027, 1, 1, 14, 0,
            tzinfo=timezone(timedelta(hours=2)),
        )

        traversal = make_traversal(timestamp=timestamp)

        self.assertEqual(
            traversal.timestamp,
            datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc),
        )

    def test_rejects_naive_timestamp(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(
                timestamp=datetime(2027, 1, 1, 12, 0)
            )

    def test_rejects_non_datetime_timestamp(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(timestamp=1_800_000_000)

    def test_rejects_empty_traversal_identifier(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(traversal_id="")

    def test_rejects_invalid_outcome(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(outcome="unknown")

    def test_accepts_string_outcome(self):
        traversal = make_traversal(outcome="success")

        self.assertIs(
            traversal.outcome,
            TraversalOutcome.SUCCESS,
        )

    def test_rejects_successful_traversal_with_error(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(error="Unexpected failure.")

    def test_accepts_failure_without_traversal_evidence(self):
        traversal = make_traversal(
            outcome=TraversalOutcome.FAILURE,
            record_ids=(),
            relation_ids=(),
            start_id=None,
            target_id=None,
            error="Traversal failed.",
        )

        self.assertEqual(
            traversal.outcome,
            TraversalOutcome.FAILURE,
        )

    def test_rejects_failure_with_traversed_records(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(
                outcome=TraversalOutcome.FAILURE,
                error="Traversal failed.",
            )

    def test_accepts_partial_traversal_with_evidence(self):
        traversal = make_traversal(
            outcome=TraversalOutcome.PARTIAL,
            record_ids=("record-a", "record-b"),
            relation_ids=("relation-ab",),
            target_id="record-b",
        )

        self.assertEqual(
            traversal.outcome,
            TraversalOutcome.PARTIAL,
        )

    def test_rejects_partial_traversal_without_evidence(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(
                outcome=TraversalOutcome.PARTIAL,
                record_ids=(),
                relation_ids=(),
            )

    def test_rejects_mismatched_start_endpoint(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(start_id="different-record")

    def test_rejects_mismatched_target_endpoint(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(target_id="different-record")

    def test_rejects_wrong_number_of_relations(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(
                relation_ids=("relation-ab",),
            )

    def test_rejects_string_record_sequence(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(record_ids="record-a")

    def test_rejects_empty_record_identifier(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(
                record_ids=("record-a", ""),
            )

    def test_rejects_non_string_rationale(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(rationale=123)

    def test_rejects_non_mapping_metadata(self):
        with self.assertRaises(MemoryRecordError):
            make_traversal(metadata=["invalid"])

    def test_serializes_timestamp_as_utc(self):
        traversal = make_traversal()

        self.assertEqual(
            traversal.to_dict()["timestamp"],
            "2027-01-01T12:00:00Z",
        )

    def test_serialization_round_trip(self):
        traversal = make_traversal()

        restored = MemoryTraversal.from_mapping(
            traversal.to_dict()
        )

        self.assertEqual(
            restored.to_dict(),
            traversal.to_dict(),
        )

    def test_rejects_missing_required_field(self):
        document = make_traversal().to_dict()
        del document["traversal_id"]

        with self.assertRaises(MemoryRecordError):
            MemoryTraversal.from_mapping(document)

    def test_rejects_invalid_serialized_timestamp(self):
        document = make_traversal().to_dict()
        document["timestamp"] = "not-a-timestamp"

        with self.assertRaises(MemoryRecordError):
            MemoryTraversal.from_mapping(document)

    def test_fingerprint_is_deterministic(self):
        traversal = make_traversal()

        self.assertEqual(
            traversal.fingerprint,
            traversal.fingerprint,
        )

    def test_metadata_is_preserved(self):
        traversal = make_traversal(
            metadata={"source": "test", "sequence": 4}
        )

        self.assertEqual(
            traversal.to_dict()["metadata"],
            {"source": "test", "sequence": 4},
        )


class MemoryJournalTraversalTests(unittest.TestCase):

    def test_appends_traversal(self):
        journal = MemoryJournal()
        traversal = make_traversal()

        journal.append(traversal)

        self.assertEqual(
            journal.snapshot(),
            (traversal,),
        )

    def test_rejects_duplicate_traversal_identifier(self):
        journal = MemoryJournal()
        traversal = make_traversal()

        journal.append(traversal)

        with self.assertRaises(DuplicateTraversalError):
            journal.append(traversal)

    def test_rejects_non_traversal_object(self):
        journal = MemoryJournal()

        with self.assertRaises(MemoryRecordError):
            journal.append({"traversal_id": "invalid"})

    def test_get_returns_existing_traversal(self):
        journal = MemoryJournal()
        traversal = make_traversal()

        journal.append(traversal)

        self.assertEqual(
            journal.get("traversal-1"),
            traversal,
        )

    def test_get_returns_none_for_unknown_traversal(self):
        journal = MemoryJournal()

        self.assertIsNone(
            journal.get("unknown"),
        )

    def test_contains_returns_true_for_existing_traversal(self):
        journal = MemoryJournal()
        journal.append(make_traversal())

        self.assertTrue(
            journal.contains("traversal-1"),
        )

    def test_contains_returns_false_for_unknown_traversal(self):
        journal = MemoryJournal()

        self.assertFalse(
            journal.contains("unknown"),
        )

    def test_by_route_returns_matching_traversals(self):
        journal = MemoryJournal()

        first = make_traversal(
            traversal_id="traversal-1",
            route_id="route-1",
        )
        second = make_traversal(
            traversal_id="traversal-2",
            route_id="route-2",
        )

        journal.append(first)
        journal.append(second)

        self.assertEqual(
            journal.by_route("route-1"),
            (first,),
        )

    def test_by_record_returns_matching_traversals(self):
        journal = MemoryJournal()

        first = make_traversal(
            traversal_id="traversal-1",
        )
        second = make_traversal(
            traversal_id="traversal-2",
            record_ids=("record-x", "record-y"),
            relation_ids=("relation-xy",),
            start_id="record-x",
            target_id="record-y",
        )

        journal.append(first)
        journal.append(second)

        self.assertEqual(
            journal.by_record("record-b"),
            (first,),
        )

    def test_snapshot_preserves_append_order(self):
        journal = MemoryJournal()

        first = make_traversal(traversal_id="first")
        second = make_traversal(traversal_id="second")

        journal.append(first)
        journal.append(second)

        self.assertEqual(
            journal.snapshot(),
            (first, second),
        )


class PreservedMemoryRouteTests(unittest.TestCase):

    def test_imports_actual_loci_memory_entry(self):
        entry = make_route_entry()

        route = PreservedMemoryRoute.from_mapping(entry)

        self.assertEqual(route.route_id, entry["route_id"])
        self.assertEqual(route.start_id, "record-a")
        self.assertEqual(route.target_id, "record-c")
        self.assertEqual(
            route.record_ids,
            ("record-a", "record-b", "record-c"),
        )
        self.assertEqual(
            route.relation_ids,
            ("relation-ab", "relation-bc"),
        )
        self.assertEqual(route.created_at, 1_800_000_000.0)
        self.assertEqual(route.last_used, 1_800_000_100.0)
        self.assertEqual(route.use_count, 3)

    def test_exports_actual_loci_memory_field_names(self):
        entry = make_route_entry()
        route = PreservedMemoryRoute.from_mapping(entry)

        self.assertEqual(route.to_dict(), entry)

        self.assertIn("start_id", route.to_dict())
        self.assertIn("target_id", route.to_dict())
        self.assertIn("last_used", route.to_dict())
        self.assertIn("use_count", route.to_dict())

        self.assertNotIn("start_record_id", route.to_dict())
        self.assertNotIn("target_record_id", route.to_dict())
        self.assertNotIn("last_used_at", route.to_dict())
        self.assertNotIn("replay_count", route.to_dict())

    def test_rejects_route_with_invalid_derived_identifier(self):
        entry = make_route_entry()
        entry["route_id"] = "not-the-derived-route-id"

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_single_record_route(self):
        entry = make_route_entry()
        entry["record_ids"] = ["record-a"]
        entry["relation_ids"] = []

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_wrong_number_of_relations(self):
        entry = make_route_entry()
        entry["relation_ids"] = ["relation-ab"]

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_mismatched_start_endpoint(self):
        entry = make_route_entry()
        entry["record_ids"][0] = "different-start"

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_mismatched_target_endpoint(self):
        entry = make_route_entry()
        entry["record_ids"][-1] = "different-target"

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_string_instead_of_record_sequence(self):
        entry = make_route_entry()
        entry["record_ids"] = "record-a"

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_negative_timestamp(self):
        entry = make_route_entry()
        entry["created_at"] = -1

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_non_finite_timestamp(self):
        entry = make_route_entry()
        entry["last_used"] = float("nan")

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_boolean_timestamp(self):
        entry = make_route_entry()
        entry["created_at"] = True

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_negative_usage_count(self):
        entry = make_route_entry()
        entry["use_count"] = -1

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_boolean_usage_count(self):
        entry = make_route_entry()
        entry["use_count"] = True

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)

    def test_rejects_non_integer_usage_count(self):
        entry = make_route_entry()
        entry["use_count"] = 2.5

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_mapping(entry)


class LociMemoryJournalDocumentTests(unittest.TestCase):

    def test_imports_schema_version_one_document(self):
        entry = make_route_entry()

        document = {
            "schema_version": 1,
            "entries": [entry],
        }

        routes = PreservedMemoryRoute.from_journal_document(
            document
        )

        self.assertEqual(len(routes), 1)
        self.assertEqual(routes[0].route_id, entry["route_id"])

    def test_rejects_unsupported_schema_version(self):
        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_journal_document(
                {
                    "schema_version": 2,
                    "entries": [],
                }
            )

    def test_rejects_non_list_entries(self):
        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_journal_document(
                {
                    "schema_version": 1,
                    "entries": {},
                }
            )

    def test_rejects_duplicate_route_identifiers(self):
        entry = make_route_entry()

        with self.assertRaises(MemoryRecordError):
            PreservedMemoryRoute.from_journal_document(
                {
                    "schema_version": 1,
                    "entries": [entry, entry],
                }
            )


class MemoryJournalRouteImportTests(unittest.TestCase):

    def test_import_does_not_change_route_usage_metadata(self):
        entry = make_route_entry()
        journal = MemoryJournal()

        journal.import_loci_journal(
            {
                "schema_version": 1,
                "entries": [entry],
            }
        )

        imported = journal.get_route(entry["route_id"])

        self.assertIsNotNone(imported)
        self.assertEqual(imported.use_count, 3)
        self.assertEqual(imported.last_used, 1_800_000_100.0)

    def test_import_preserves_route_snapshot(self):
        entry = make_route_entry()
        journal = MemoryJournal()

        journal.import_loci_journal(
            {
                "schema_version": 1,
                "entries": [entry],
            }
        )

        imported = journal.get_route(entry["route_id"])

        self.assertEqual(imported.to_dict(), entry)

    def test_rejects_duplicate_import(self):
        entry = make_route_entry()
        journal = MemoryJournal()

        document = {
            "schema_version": 1,
            "entries": [entry],
        }

        journal.import_loci_journal(document)

        with self.assertRaises(MemoryJournalError):
            journal.import_loci_journal(document)

    def test_bridge_serialization_is_deterministic(self):
        entry = make_route_entry()
        journal = MemoryJournal()

        journal.import_loci_journal(
            {
                "schema_version": 1,
                "entries": [entry],
            }
        )

        first = journal.canonical_json()
        second = journal.canonical_json()

        self.assertEqual(first, second)

    def test_bridge_round_trip_preserves_route(self):
        entry = make_route_entry()
        journal = MemoryJournal()

        journal.import_loci_journal(
            {
                "schema_version": 1,
                "entries": [entry],
            }
        )

        restored = MemoryJournal.from_mapping(
            journal.to_dict()
        )

        imported = restored.get_route(entry["route_id"])

        self.assertIsNotNone(imported)
        self.assertEqual(imported.to_dict(), entry)

    def test_routes_are_returned_in_identifier_order(self):
        first = make_route_entry()
        second = make_route_entry()
        second["start_id"] = "record-x"
        second["record_ids"] = [
            "record-x",
            "record-y",
            "record-z",
        ]

        payload = json.dumps(
            [
                second["start_id"],
                second["target_id"],
                second["relation_ids"],
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        second["route_id"] = hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

        journal = MemoryJournal()
        journal.import_loci_journal(
            {
                "schema_version": 1,
                "entries": [first, second],
            }
        )

        routes = journal.routes()

        self.assertEqual(
            [route.route_id for route in routes],
            sorted([first["route_id"], second["route_id"]]),
        )


class MemoryJournalSerializationTests(unittest.TestCase):

    def test_serializes_empty_journal(self):
        journal = MemoryJournal()

        self.assertEqual(
            journal.to_dict(),
            {
                "schema_version": 1,
                "traversals": [],
                "routes": [],
            },
        )

    def test_round_trip_preserves_traversals(self):
        traversal = make_traversal()
        journal = MemoryJournal(traversals=(traversal,))

        restored = MemoryJournal.from_mapping(
            journal.to_dict()
        )

        self.assertEqual(
            restored.snapshot()[0].to_dict(),
            traversal.to_dict(),
        )

    def test_round_trip_preserves_traversals_and_routes(self):
        traversal = make_traversal()
        route = PreservedMemoryRoute.from_mapping(
            make_route_entry()
        )

        journal = MemoryJournal(
            traversals=(traversal,),
            routes=(route,),
        )

        restored = MemoryJournal.from_mapping(
            journal.to_dict()
        )

        self.assertEqual(
            restored.snapshot()[0].to_dict(),
            traversal.to_dict(),
        )
        self.assertEqual(
            restored.get_route(route.route_id).to_dict(),
            route.to_dict(),
        )

    def test_rejects_unsupported_schema_version(self):
        with self.assertRaises(MemoryJournalError):
            MemoryJournal.from_mapping(
                {
                    "schema_version": 2,
                    "traversals": [],
                    "routes": [],
                }
            )

    def test_rejects_non_list_traversals(self):
        with self.assertRaises(MemoryJournalError):
            MemoryJournal.from_mapping(
                {
                    "schema_version": 1,
                    "traversals": {},
                    "routes": [],
                }
            )

    def test_rejects_non_list_routes(self):
        with self.assertRaises(MemoryJournalError):
            MemoryJournal.from_mapping(
                {
                    "schema_version": 1,
                    "traversals": [],
                    "routes": {},
                }
            )

    def test_fingerprint_is_deterministic(self):
        journal = MemoryJournal(
            traversals=(make_traversal(),)
        )

        self.assertEqual(
            journal.fingerprint,
            journal.fingerprint,
        )


if __name__ == "__main__":
    unittest.main()