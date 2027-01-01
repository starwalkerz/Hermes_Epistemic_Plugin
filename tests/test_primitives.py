
"""Tests for foundational Hermes Epistemic primitives."""

import math
import unittest

from hermes_epistemic.primitives import (
    FrozenObject,
    Identity,
    InvalidIdentityError,
    InvalidJsonValueError,
    InvalidVersionError,
    Version,
    VersionPair,
    canonical_json,
    freeze_json,
    json_fingerprint,
    thaw_json,
)


class TestFrozenObject(unittest.TestCase):

    def test_entries_are_sorted(self):
        value = freeze_json({"z": 1, "a": 2})

        self.assertIsInstance(value, FrozenObject)
        self.assertEqual(
            tuple(value.items()),
            (("a", 2), ("z", 1)),
        )

    def test_entries_are_immutable(self):
        value = freeze_json({"a": 1})

        with self.assertRaises(TypeError):
            value["a"] = 2

    def test_direct_construction_rejects_mutable_storage(self):
        with self.assertRaises(InvalidJsonValueError):
            FrozenObject([("a", 1)])

    def test_direct_construction_rejects_unsorted_entries(self):
        with self.assertRaises(InvalidJsonValueError):
            FrozenObject((("z", 1), ("a", 2)))

    def test_direct_construction_rejects_duplicate_keys(self):
        with self.assertRaises(InvalidJsonValueError):
            FrozenObject((("a", 1), ("a", 2)))

    def test_direct_construction_rejects_invalid_entries(self):
        with self.assertRaises(InvalidJsonValueError):
            FrozenObject((("a", 1, 2),))


class TestFreezeJson(unittest.TestCase):

    def test_freezes_nested_objects_and_arrays(self):
        original = {
            "name": "agent",
            "attributes": {
                "enabled": True,
                "scores": [1, 2, 3],
            },
        }

        frozen = freeze_json(original)

        self.assertIsInstance(frozen, FrozenObject)
        self.assertIsInstance(frozen["attributes"], FrozenObject)
        self.assertEqual(
            frozen["attributes"]["scores"],
            (1, 2, 3),
        )

    def test_original_mutation_does_not_change_frozen_value(self):
        original = {"items": [1, 2]}
        frozen = freeze_json(original)

        original["items"].append(3)

        self.assertEqual(frozen["items"], (1, 2))

    def test_supports_shared_non_cyclic_references(self):
        shared = {"value": 1}

        frozen = freeze_json({
            "first": shared,
            "second": shared,
        })

        self.assertEqual(
            frozen["first"],
            frozen["second"],
        )

    def test_rejects_cyclic_mapping(self):
        value = {}
        value["self"] = value

        with self.assertRaises(InvalidJsonValueError):
            freeze_json(value)

    def test_rejects_cyclic_array(self):
        value = []
        value.append(value)

        with self.assertRaises(InvalidJsonValueError):
            freeze_json(value)

    def test_rejects_non_string_keys(self):
        with self.assertRaises(InvalidJsonValueError):
            freeze_json({1: "invalid"})

    def test_rejects_nan(self):
        with self.assertRaises(InvalidJsonValueError):
            freeze_json(math.nan)

    def test_rejects_positive_infinity(self):
        with self.assertRaises(InvalidJsonValueError):
            freeze_json(math.inf)

    def test_rejects_negative_infinity(self):
        with self.assertRaises(InvalidJsonValueError):
            freeze_json(-math.inf)

    def test_rejects_unsupported_objects(self):
        with self.assertRaises(InvalidJsonValueError):
            freeze_json({1, 2, 3})

    def test_boolean_is_not_treated_as_integer(self):
        frozen = freeze_json(True)

        self.assertIs(frozen, True)
        self.assertIsInstance(frozen, bool)

    def test_accepts_null(self):
        self.assertIsNone(freeze_json(None))


class TestThawJson(unittest.TestCase):

    def test_thaws_objects(self):
        frozen = freeze_json({"a": 1})

        thawed = thaw_json(frozen)

        self.assertEqual(thawed, {"a": 1})
        self.assertIsInstance(thawed, dict)

    def test_thaws_arrays_as_lists(self):
        frozen = freeze_json((1, 2, 3))

        thawed = thaw_json(frozen)

        self.assertEqual(thawed, [1, 2, 3])
        self.assertIsInstance(thawed, list)

    def test_thawed_values_are_independent(self):
        frozen = freeze_json({"items": [1, 2]})

        first = thaw_json(frozen)
        second = thaw_json(frozen)

        first["items"].append(3)

        self.assertEqual(second["items"], [1, 2])


class TestCanonicalJson(unittest.TestCase):

    def test_object_order_is_deterministic(self):
        first = canonical_json({"b": 2, "a": 1})
        second = canonical_json({"a": 1, "b": 2})

        self.assertEqual(first, second)

    def test_nested_order_is_deterministic(self):
        first = canonical_json({
            "outer": {
                "z": 1,
                "a": 2,
            }
        })

        second = canonical_json({
            "outer": {
                "a": 2,
                "z": 1,
            }
        })

        self.assertEqual(first, second)

    def test_serialization_has_no_unnecessary_whitespace(self):
        self.assertEqual(
            canonical_json({"a": [1, 2]}),
            '{"a":[1,2]}',
        )

    def test_unicode_is_preserved(self):
        self.assertEqual(
            canonical_json({"name": "Helsinki"}),
            '{"name":"Helsinki"}',
        )

    def test_rejects_non_finite_numbers(self):
        with self.assertRaises(InvalidJsonValueError):
            canonical_json(math.nan)


class TestJsonFingerprint(unittest.TestCase):

    def test_identical_values_have_identical_fingerprints(self):
        first = json_fingerprint({"a": 1, "b": 2})
        second = json_fingerprint({"b": 2, "a": 1})

        self.assertEqual(first, second)

    def test_different_values_have_different_fingerprints(self):
        first = json_fingerprint({"value": 1})
        second = json_fingerprint({"value": 2})

        self.assertNotEqual(first, second)

    def test_fingerprint_is_sha256_hex(self):
        fingerprint = json_fingerprint({"value": 1})

        self.assertEqual(len(fingerprint), 64)

        self.assertTrue(
            all(
                character in "0123456789abcdef"
                for character in fingerprint
            )
        )


class TestIdentity(unittest.TestCase):

    def test_creates_valid_identity(self):
        identity = Identity(
            namespace="hermes",
            identifier="agent-001",
        )

        self.assertEqual(
            str(identity),
            "hermes:agent-001",
        )

    def test_parses_identity(self):
        identity = Identity.parse("hermes:agent-001")

        self.assertEqual(identity.namespace, "hermes")
        self.assertEqual(identity.identifier, "agent-001")

    def test_parse_round_trip(self):
        original = Identity("hermes", "agent-001")

        self.assertEqual(
            Identity.parse(str(original)),
            original,
        )

    def test_identity_equality(self):
        first = Identity("hermes", "agent-001")
        second = Identity("hermes", "agent-001")

        self.assertEqual(first, second)

    def test_namespace_difference_changes_identity(self):
        first = Identity("hermes", "agent-001")
        second = Identity("learnharness", "agent-001")

        self.assertNotEqual(first, second)

    def test_rejects_uppercase_namespace(self):
        with self.assertRaises(InvalidIdentityError):
            Identity("Hermes", "agent-001")

    def test_rejects_empty_namespace(self):
        with self.assertRaises(InvalidIdentityError):
            Identity("", "agent-001")

    def test_rejects_empty_identifier(self):
        with self.assertRaises(InvalidIdentityError):
            Identity("hermes", "")

    def test_rejects_whitespace_identifier(self):
        with self.assertRaises(InvalidIdentityError):
            Identity("hermes", "agent 001")

    def test_rejects_missing_separator(self):
        with self.assertRaises(InvalidIdentityError):
            Identity.parse("hermes-agent-001")

    def test_rejects_multiple_separators(self):
        with self.assertRaises(InvalidIdentityError):
            Identity.parse("hermes:agent:001")


class TestVersion(unittest.TestCase):

    def test_creates_version(self):
        version = Version(1, 2, 3)

        self.assertEqual(str(version), "1.2.3")

    def test_parses_version(self):
        version = Version.parse("1.2.3")

        self.assertEqual(
            version,
            Version(1, 2, 3),
        )

    def test_version_round_trip(self):
        original = Version(2, 4, 6)

        self.assertEqual(
            Version.parse(str(original)),
            original,
        )

    def test_versions_are_ordered(self):
        self.assertLess(
            Version(1, 0, 0),
            Version(1, 1, 0),
        )

        self.assertLess(
            Version(1, 1, 0),
            Version(2, 0, 0),
        )

    def test_rejects_negative_components(self):
        with self.assertRaises(InvalidVersionError):
            Version(-1, 0, 0)

    def test_rejects_boolean_components(self):
        with self.assertRaises(InvalidVersionError):
            Version(True, 0, 0)

    def test_rejects_non_integer_components(self):
        with self.assertRaises(InvalidVersionError):
            Version(1, 2.5, 3)

    def test_rejects_leading_zeroes(self):
        with self.assertRaises(InvalidVersionError):
            Version.parse("01.2.3")

    def test_rejects_incomplete_version(self):
        with self.assertRaises(InvalidVersionError):
            Version.parse("1.2")

    def test_rejects_prerelease_version(self):
        with self.assertRaises(InvalidVersionError):
            Version.parse("1.2.3-alpha")


class TestVersionPair(unittest.TestCase):

    def test_stores_independent_versions(self):
        versions = VersionPair(
            schema_version=Version(1, 0, 0),
            contract_version=Version(2, 1, 0),
        )

        self.assertEqual(
            versions.schema_version,
            Version(1, 0, 0),
        )

        self.assertEqual(
            versions.contract_version,
            Version(2, 1, 0),
        )

    def test_rejects_invalid_schema_version(self):
        with self.assertRaises(InvalidVersionError):
            VersionPair(
                schema_version="1.0.0",
                contract_version=Version(1, 0, 0),
            )

    def test_rejects_invalid_contract_version(self):
        with self.assertRaises(InvalidVersionError):
            VersionPair(
                schema_version=Version(1, 0, 0),
                contract_version="1.0.0",
            )


if __name__ == "__main__":
    unittest.main()
