"""Tests for deterministic finite information-loss auditing."""

import json
import math
import unittest

from fractions import Fraction

from transformation.information import FiniteDistribution
from transformation.primitives import FiniteMapping

from hermes_epistemic.entropy_audit import (
    EntropyAudit,
    EntropyAuditError,
    audit_compression,
)


def make_distribution():
    return FiniteDistribution(
        {
            "a": Fraction(1, 2),
            "b": Fraction(1, 4),
            "c": Fraction(1, 4),
        }
    )


def make_identity_mapping():
    return FiniteMapping(
        domain={"a", "b", "c"},
        codomain={"a", "b", "c"},
        assignments={
            "a": "a",
            "b": "b",
            "c": "c",
        },
    )


class EntropyAuditTests(unittest.TestCase):

    def test_identity_mapping_has_zero_information_loss(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertAlmostEqual(
            result.information_loss_bits,
            0.0,
        )

        self.assertTrue(result.preserves_information)

    def test_identity_mapping_preserves_entropy(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertAlmostEqual(
            result.source_entropy_bits,
            result.compressed_entropy_bits,
        )

    def test_bijective_mapping_has_zero_information_loss(self):
        mapping = FiniteMapping(
            domain={"a", "b", "c"},
            codomain={"x", "y", "z"},
            assignments={
                "a": "z",
                "b": "x",
                "c": "y",
            },
        )

        result = audit_compression(
            make_distribution(),
            mapping,
        )

        self.assertAlmostEqual(
            result.information_loss_bits,
            0.0,
        )

    def test_constant_mapping_loses_all_entropy(self):
        mapping = FiniteMapping(
            domain={"a", "b", "c"},
            codomain={"x"},
            assignments={
                "a": "x",
                "b": "x",
                "c": "x",
            },
        )

        result = audit_compression(
            make_distribution(),
            mapping,
        )

        self.assertAlmostEqual(
            result.compressed_entropy_bits,
            0.0,
        )

        self.assertAlmostEqual(
            result.information_loss_bits,
            result.source_entropy_bits,
        )

    def test_many_to_one_mapping_measures_half_bit_loss(self):
        mapping = FiniteMapping(
            domain={"a", "b", "c"},
            codomain={"x", "y"},
            assignments={
                "a": "x",
                "b": "y",
                "c": "y",
            },
        )

        result = audit_compression(
            make_distribution(),
            mapping,
        )

        self.assertAlmostEqual(
            result.source_entropy_bits,
            1.5,
        )

        self.assertAlmostEqual(
            result.compressed_entropy_bits,
            1.0,
        )

        self.assertAlmostEqual(
            result.information_loss_bits,
            0.5,
        )

    def test_support_sizes_are_recorded(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertEqual(
            result.source_support_size,
            3,
        )

        self.assertEqual(
            result.compressed_support_size,
            3,
        )

    def test_compressed_support_size_reflects_collisions(self):
        mapping = FiniteMapping(
            domain={"a", "b", "c"},
            codomain={"x", "y"},
            assignments={
                "a": "x",
                "b": "y",
                "c": "y",
            },
        )

        result = audit_compression(
            make_distribution(),
            mapping,
        )

        self.assertEqual(
            result.compressed_support_size,
            2,
        )

    def test_rejects_non_distribution_input(self):
        with self.assertRaises(EntropyAuditError):
            audit_compression(
                {"a": Fraction(1, 1)},
                make_identity_mapping(),
            )

    def test_rejects_non_mapping_input(self):
        with self.assertRaises(EntropyAuditError):
            audit_compression(
                make_distribution(),
                {"a": "x"},
            )

    def test_rejects_incomplete_mapping(self):
        mapping = FiniteMapping(
            domain={"a", "b"},
            codomain={"x", "y"},
            assignments={
                "a": "x",
                "b": "y",
            },
        )

        with self.assertRaises(EntropyAuditError):
            audit_compression(
                make_distribution(),
                mapping,
            )

    def test_uses_measurement_evidence_classification(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertEqual(
            result.evidence_kind,
            "measurement",
        )

    def test_does_not_claim_semantic_preservation(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertIsNone(
            result.is_semantically_preserving,
        )

        self.assertFalse(
            result.to_dict()["semantic_preservation_established"],
        )

    def test_preserves_distinction_between_information_and_meaning(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertTrue(result.preserves_information)

        self.assertIsNone(
            result.is_semantically_preserving,
        )

    def test_serialization_is_deterministic(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertEqual(
            result.canonical_json(),
            result.canonical_json(),
        )

    def test_serialization_is_valid_json(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        restored = json.loads(result.canonical_json())

        self.assertEqual(
            restored["evidence_kind"],
            "measurement",
        )

        self.assertFalse(
            restored["semantic_preservation_established"],
        )

    def test_fingerprint_is_deterministic(self):
        result = audit_compression(
            make_distribution(),
            make_identity_mapping(),
        )

        self.assertEqual(
            result.fingerprint,
            result.fingerprint,
        )

        self.assertEqual(
            len(result.fingerprint),
            64,
        )


class EntropyAuditRecordTests(unittest.TestCase):

    def test_rejects_negative_source_entropy(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=-1.0,
                compressed_entropy_bits=0.0,
                information_loss_bits=0.0,
                source_support_size=1,
                compressed_support_size=1,
            )

    def test_rejects_negative_compressed_entropy(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=1.0,
                compressed_entropy_bits=-1.0,
                information_loss_bits=2.0,
                source_support_size=2,
                compressed_support_size=1,
            )

    def test_rejects_negative_information_loss(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=1.0,
                compressed_entropy_bits=1.0,
                information_loss_bits=-0.5,
                source_support_size=2,
                compressed_support_size=1,
            )

    def test_rejects_inconsistent_entropy_difference(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=2.0,
                compressed_entropy_bits=1.0,
                information_loss_bits=0.5,
                source_support_size=4,
                compressed_support_size=2,
            )

    def test_rejects_non_finite_measurement(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=float("nan"),
                compressed_entropy_bits=0.0,
                information_loss_bits=0.0,
                source_support_size=1,
                compressed_support_size=1,
            )

    def test_rejects_invalid_support_size(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=0.0,
                compressed_entropy_bits=0.0,
                information_loss_bits=0.0,
                source_support_size=0,
                compressed_support_size=0,
            )

    def test_rejects_increased_support_size(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=1.0,
                compressed_entropy_bits=1.0,
                information_loss_bits=0.0,
                source_support_size=2,
                compressed_support_size=3,
            )

    def test_rejects_wrong_evidence_classification(self):
        with self.assertRaises(EntropyAuditError):
            EntropyAudit(
                source_entropy_bits=1.0,
                compressed_entropy_bits=1.0,
                information_loss_bits=0.0,
                source_support_size=2,
                compressed_support_size=2,
                evidence_kind="assertion",
            )


if __name__ == "__main__":
    unittest.main()