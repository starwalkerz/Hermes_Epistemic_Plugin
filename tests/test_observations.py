
"""Tests for Hermes Epistemic observation records."""

import math
import unittest

from datetime import datetime, timedelta, timezone

from hermes_epistemic.observations import (
    ObservationError,
    ObservationRecord,
    SourceDescriptorRecord,
    SourceKernelIntegrationError,
    SourceRecord,
)

from hermes_epistemic.primitives import (
    FrozenObject,
)


class TestSourceRecord(unittest.TestCase):

    def setUp(self):
        self.source = SourceRecord(
            source_id="source-001",
            provider="example-provider",
            name="Example Source",
            endpoint="https://example.com/data",
            description="An external data source.",
            metadata={
                "region": "eu",
                "version": 1,
            },
        )

    def test_creates_source_record(self):
        self.assertEqual(
            self.source.source_id,
            "source-001",
        )

        self.assertEqual(
            self.source.provider,
            "example-provider",
        )

    def test_metadata_is_immutable(self):
        self.assertIsInstance(
            self.source.metadata,
            FrozenObject,
        )

        with self.assertRaises(TypeError):
            self.source.metadata["region"] = "us"

    def test_original_metadata_mutation_does_not_change_record(self):
        metadata = {"region": "eu"}

        source = SourceRecord(
            source_id="source-001",
            provider="example-provider",
            name="Example",
            metadata=metadata,
        )

        metadata["region"] = "us"

        self.assertEqual(
            source.metadata["region"],
            "eu",
        )

    def test_rejects_empty_source_identity(self):
        with self.assertRaises(ObservationError):
            SourceRecord(
                source_id="",
                provider="example-provider",
                name="Example",
            )

    def test_rejects_empty_provider(self):
        with self.assertRaises(ObservationError):
            SourceRecord(
                source_id="source-001",
                provider="",
                name="Example",
            )

    def test_rejects_empty_name(self):
        with self.assertRaises(ObservationError):
            SourceRecord(
                source_id="source-001",
                provider="example-provider",
                name="",
            )

    def test_rejects_invalid_endpoint(self):
        with self.assertRaises(ObservationError):
            SourceRecord(
                source_id="source-001",
                provider="example-provider",
                name="Example",
                endpoint=" ",
            )

    def test_rejects_non_mapping_metadata(self):
        with self.assertRaises(ObservationError):
            SourceRecord(
                source_id="source-001",
                provider="example-provider",
                name="Example",
                metadata=[1, 2],
            )

    def test_rejects_non_string_metadata_keys(self):
        with self.assertRaises(ObservationError):
            SourceRecord(
                source_id="source-001",
                provider="example-provider",
                name="Example",
                metadata={1: "invalid"},
            )

    def test_rejects_non_finite_metadata(self):
        with self.assertRaises(ObservationError):
            SourceRecord(
                source_id="source-001",
                provider="example-provider",
                name="Example",
                metadata={"value": math.nan},
            )

    def test_to_dict_returns_independent_data(self):
        result = self.source.to_dict()

        result["metadata"]["region"] = "us"

        self.assertEqual(
            self.source.metadata["region"],
            "eu",
        )

    def test_source_fingerprint_is_deterministic(self):
        first = self.source.fingerprint
        second = self.source.fingerprint

        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)

    def test_metadata_order_does_not_change_fingerprint(self):
        first = SourceRecord(
            source_id="source-001",
            provider="example-provider",
            name="Example",
            metadata={"a": 1, "b": 2},
        )

        second = SourceRecord(
            source_id="source-001",
            provider="example-provider",
            name="Example",
            metadata={"b": 2, "a": 1},
        )

        self.assertEqual(
            first.fingerprint,
            second.fingerprint,
        )

    def test_different_sources_have_different_fingerprints(self):
        second = SourceRecord(
            source_id="source-002",
            provider="example-provider",
            name="Example",
            metadata={"region": "eu", "version": 1},
        )

        self.assertNotEqual(
            self.source.fingerprint,
            second.fingerprint,
        )


class TestSourceDescriptorRecord(unittest.TestCase):

    def setUp(self):
        self.descriptor = SourceDescriptorRecord(
            provider="example-provider",
            description="Example adapter.",
            version="1.0.0",
            metadata={"protocol": "json"},
        )

    def test_creates_descriptor(self):
        self.assertEqual(
            self.descriptor.provider,
            "example-provider",
        )

        self.assertEqual(
            self.descriptor.version,
            "1.0.0",
        )

    def test_metadata_is_immutable(self):
        with self.assertRaises(TypeError):
            self.descriptor.metadata["protocol"] = "xml"

    def test_rejects_empty_provider(self):
        with self.assertRaises(ObservationError):
            SourceDescriptorRecord(provider="")

    def test_rejects_empty_version(self):
        with self.assertRaises(ObservationError):
            SourceDescriptorRecord(
                provider="example-provider",
                version=" ",
            )

    def test_rejects_invalid_metadata(self):
        with self.assertRaises(ObservationError):
            SourceDescriptorRecord(
                provider="example-provider",
                metadata={"invalid": math.inf},
            )

    def test_to_dict_preserves_optional_fields(self):
        result = self.descriptor.to_dict()

        self.assertEqual(
            result,
            {
                "provider": "example-provider",
                "description": "Example adapter.",
                "version": "1.0.0",
                "metadata": {"protocol": "json"},
            },
        )


class TestObservationRecord(unittest.TestCase):

    def setUp(self):
        self.source = SourceRecord(
            source_id="source-001",
            provider="example-provider",
            name="Example Source",
            endpoint="https://example.com/data",
        )

        self.descriptor = SourceDescriptorRecord(
            provider="example-provider",
            description="Example implementation.",
            version="1.0.0",
        )

        self.retrieved_at = datetime(
            2027,
            1,
            1,
            12,
            0,
            0,
            tzinfo=timezone.utc,
        )

        self.observation = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-001",
            operation="read",
            retrieved_at=self.retrieved_at,
            value={
                "temperature": 20.5,
                "unit": "celsius",
            },
            request={
                "resource": "weather",
            },
            parents=(),
            context="weather-query",
            descriptor=self.descriptor,
        )

    def test_creates_observation(self):
        self.assertEqual(
            self.observation.identifier,
            "observation-001",
        )

        self.assertEqual(
            self.observation.adapter_identifier,
            "example-adapter",
        )

        self.assertEqual(
            self.observation.operation,
            "read",
        )

    def test_source_and_adapter_identities_remain_distinct(self):
        self.assertEqual(
            self.observation.source.source_id,
            "source-001",
        )

        self.assertEqual(
            self.observation.adapter_identifier,
            "example-adapter",
        )

    def test_value_is_immutable(self):
        self.assertIsInstance(
            self.observation.value,
            FrozenObject,
        )

        with self.assertRaises(TypeError):
            self.observation.value["temperature"] = 30

    def test_request_is_immutable(self):
        with self.assertRaises(TypeError):
            self.observation.request["resource"] = "other"

    def test_original_value_mutation_does_not_change_record(self):
        original = {"value": [1, 2]}

        observation = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-002",
            operation="read",
            retrieved_at=self.retrieved_at,
            value=original,
        )

        original["value"].append(3)

        self.assertEqual(
            observation.value["value"],
            (1, 2),
        )

    def test_rejects_invalid_source(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source="source-001",
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at=self.retrieved_at,
                value={},
            )

    def test_rejects_empty_adapter_identity(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="",
                identifier="observation-001",
                operation="read",
                retrieved_at=self.retrieved_at,
                value={},
            )

    def test_rejects_empty_observation_identity(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="",
                operation="read",
                retrieved_at=self.retrieved_at,
                value={},
            )

    def test_rejects_empty_operation(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation=" ",
                retrieved_at=self.retrieved_at,
                value={},
            )

    def test_rejects_naive_timestamp(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at=datetime(2027, 1, 1),
                value={},
            )

    def test_rejects_invalid_timestamp(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at="2027-01-01T12:00:00Z",
                value={},
            )

    def test_rejects_cyclic_observation_value(self):
        value = {}
        value["self"] = value

        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at=self.retrieved_at,
                value=value,
            )

    def test_rejects_non_finite_observation_value(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at=self.retrieved_at,
                value={"value": math.nan},
            )

    def test_rejects_mutable_parent_collection(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at=self.retrieved_at,
                value={},
                parents=["parent-001"],
            )

    def test_rejects_empty_parent_reference(self):
        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at=self.retrieved_at,
                value={},
                parents=("",),
            )

    def test_preserves_parent_order(self):
        observation = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-002",
            operation="read",
            retrieved_at=self.retrieved_at,
            value={},
            parents=("parent-002", "parent-001"),
        )

        self.assertEqual(
            observation.parents,
            ("parent-002", "parent-001"),
        )

    def test_rejects_descriptor_provider_mismatch(self):
        descriptor = SourceDescriptorRecord(
            provider="different-provider",
        )

        with self.assertRaises(ObservationError):
            ObservationRecord(
                source=self.source,
                adapter_identifier="example-adapter",
                identifier="observation-001",
                operation="read",
                retrieved_at=self.retrieved_at,
                value={},
                descriptor=descriptor,
            )

    def test_allows_absent_descriptor(self):
        observation = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-002",
            operation="read",
            retrieved_at=self.retrieved_at,
            value={},
        )

        self.assertIsNone(observation.descriptor)

    def test_allows_null_observation_value(self):
        observation = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-002",
            operation="read",
            retrieved_at=self.retrieved_at,
            value=None,
        )

        self.assertIsNone(observation.value)

    def test_allows_null_request(self):
        observation = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-002",
            operation="read",
            retrieved_at=self.retrieved_at,
            value={},
        )

        self.assertIsNone(observation.request)

    def test_source_fingerprint_is_exposed(self):
        self.assertEqual(
            self.observation.source_fingerprint,
            self.source.fingerprint,
        )

    def test_observation_fingerprint_is_deterministic(self):
        self.assertEqual(
            self.observation.fingerprint,
            self.observation.fingerprint,
        )

    def test_different_values_have_different_fingerprints(self):
        second = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-001",
            operation="read",
            retrieved_at=self.retrieved_at,
            value={"temperature": 21.5},
            request={"resource": "weather"},
            context="weather-query",
            descriptor=self.descriptor,
        )

        self.assertNotEqual(
            self.observation.fingerprint,
            second.fingerprint,
        )

    def test_equivalent_timezone_instants_have_same_fingerprint(self):
        alternate_timestamp = datetime(
            2027,
            1,
            1,
            14,
            0,
            0,
            tzinfo=timezone(timedelta(hours=2)),
        )

        second = ObservationRecord(
            source=self.source,
            adapter_identifier="example-adapter",
            identifier="observation-001",
            operation="read",
            retrieved_at=alternate_timestamp,
            value={
                "temperature": 20.5,
                "unit": "celsius",
            },
            request={"resource": "weather"},
            context="weather-query",
            descriptor=self.descriptor,
        )

        self.assertEqual(
            self.observation.fingerprint,
            second.fingerprint,
        )

    def test_to_dict_returns_independent_data(self):
        result = self.observation.to_dict()

        result["value"]["temperature"] = 100

        self.assertEqual(
            self.observation.value["temperature"],
            20.5,
        )

    def test_to_dict_normalizes_timestamp_to_utc(self):
        result = self.observation.to_dict()

        self.assertEqual(
            result["retrieved_at"],
            "2027-01-01T12:00:00Z",
        )

    def test_canonical_json_is_deterministic(self):
        self.assertEqual(
            self.observation.canonical_json(),
            self.observation.canonical_json(),
        )


class TestSourceKernelIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            import source_kernel

            cls.source_kernel = source_kernel

        except ImportError:
            raise unittest.SkipTest(
                "SourceKernel is not installed."
            )

    def setUp(self):
        sk = self.source_kernel

        self.source = sk.Source(
            source_id="source-001",
            provider="example-provider",
            name="Example Source",
            endpoint="https://example.com/data",
            metadata={"region": "eu"},
        )

        self.descriptor = sk.SourceDescriptor(
            provider="example-provider",
            description="Example adapter.",
            version="1.0.0",
        )

        self.adapter = self._make_adapter()

        self.observation = sk.Observation(
            identifier="observation-001",
            value={"result": 42},
            provenance=sk.ObservationProvenance(
                source="example-adapter",
                operation=sk.Capability.READ,
                retrieved_at=datetime(
                    2027,
                    1,
                    1,
                    12,
                    0,
                    tzinfo=timezone.utc,
                ),
                request={"resource": "example"},
                parents=(),
                context="test-context",
            ),
        )

    def _make_adapter(self):
        sk = self.source_kernel

        class ExampleAdapter(sk.SourceAdapter):

            def __init__(self):
                super().__init__(
                    identifier="example-adapter",
                    capabilities=sk.CapabilitySet(
                        supported=(sk.Capability.READ,)
                    ),
                )

            def _acquire(self, operation, request=None):
                return ()

        return ExampleAdapter()

    def test_source_conversion(self):
        record = SourceRecord.from_source_kernel(
            self.source
        )

        self.assertEqual(
            record.source_id,
            "source-001",
        )

        self.assertEqual(
            record.provider,
            "example-provider",
        )

    def test_descriptor_conversion(self):
        record = SourceDescriptorRecord.from_source_kernel(
            self.descriptor
        )

        self.assertEqual(
            record.provider,
            "example-provider",
        )

        self.assertEqual(
            record.version,
            "1.0.0",
        )

    def test_observation_conversion(self):
        record = ObservationRecord.from_source_kernel(
            source=self.source,
            observation=self.observation,
            descriptor=self.descriptor,
            adapter=self.adapter,
        )

        self.assertEqual(
            record.identifier,
            "observation-001",
        )

        self.assertEqual(
            record.adapter_identifier,
            "example-adapter",
        )

        self.assertEqual(
            record.operation,
            "read",
        )

        self.assertEqual(
            record.value["result"],
            42,
        )

    def test_conversion_without_adapter(self):
        record = ObservationRecord.from_source_kernel(
            source=self.source,
            observation=self.observation,
        )

        self.assertEqual(
            record.adapter_identifier,
            "example-adapter",
        )

    def test_rejects_invalid_provenance(self):
        sk = self.source_kernel

        invalid = sk.Observation(
            identifier="observation-invalid",
            value={"result": 42},
            provenance=sk.ObservationProvenance(
                source="different-adapter",
                operation=sk.Capability.READ,
                retrieved_at=datetime.now(timezone.utc),
            ),
        )

        with self.assertRaises(SourceKernelIntegrationError):
            ObservationRecord.from_source_kernel(
                source=self.source,
                observation=invalid,
                adapter=self.adapter,
            )

    def test_rejects_unsupported_observation_value(self):
        sk = self.source_kernel

        invalid = sk.Observation(
            identifier="observation-invalid",
            value={1, 2, 3},
            provenance=sk.ObservationProvenance(
                source="example-adapter",
                operation=sk.Capability.READ,
                retrieved_at=datetime.now(timezone.utc),
            ),
        )

        with self.assertRaises(SourceKernelIntegrationError):
            ObservationRecord.from_source_kernel(
                source=self.source,
                observation=invalid,
                adapter=self.adapter,
            )

    def test_rejects_descriptor_provider_mismatch(self):
        sk = self.source_kernel

        descriptor = sk.SourceDescriptor(
            provider="different-provider",
        )

        with self.assertRaises(SourceKernelIntegrationError):
            ObservationRecord.from_source_kernel(
                source=self.source,
                observation=self.observation,
                descriptor=descriptor,
            )


if __name__ == "__main__":
    unittest.main()
