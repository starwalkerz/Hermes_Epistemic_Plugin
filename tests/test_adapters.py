
"""Tests for Hermes Epistemic runtime adapter contracts."""

import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier

from hermes_epistemic.adapters import (
    ADAPTER_SCHEMA_VERSION,
    AdapterDescriptor,
    AdapterError,
    AdapterExecutionError,
    AdapterOperation,
    AdapterRegistry,
    AdapterRequest,
    AdapterResponse,
    AdapterValidationError,
    DuplicateAdapterError,
    RuntimeAdapter,
    UndeclaredOperationError,
    UnknownAdapterError,
)


class EchoAdapter(RuntimeAdapter):
    """Minimal adapter used to exercise the runtime boundary."""

    def execute_operation(self, operation, payload):
        if operation.name == "fail":
            raise ValueError("Simulated runtime failure.")

        if operation.name == "contract_error":
            raise AdapterValidationError(
                "Simulated adapter contract failure."
            )

        if operation.name == "invalid_result":
            return None

        return {
            "received": dict(payload),
            "operation": operation.name,
        }


class TestAdapterOperation(unittest.TestCase):
    """Tests for immutable operation declarations."""

    def test_valid_operation(self):
        operation = AdapterOperation(
            name="observe",
            required_capabilities=("read", "inspect"),
            description="Observe runtime state.",
        )

        self.assertEqual(operation.name, "observe")
        self.assertEqual(
            operation.required_capabilities,
            ("read", "inspect"),
        )
        self.assertEqual(
            operation.description,
            "Observe runtime state.",
        )

    def test_capability_list_is_normalized_to_tuple(self):
        operation = AdapterOperation(
            name="observe",
            required_capabilities=["read", "inspect"],
        )

        self.assertEqual(
            operation.required_capabilities,
            ("read", "inspect"),
        )
        self.assertIsInstance(
            operation.required_capabilities,
            tuple,
        )

    def test_empty_operation_name_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterOperation(name="")

    def test_non_string_operation_name_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterOperation(name=123)

    def test_surrounding_whitespace_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterOperation(name=" observe ")

    def test_non_string_description_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterOperation(
                name="observe",
                description=123,
            )

    def test_invalid_capability_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterOperation(
                name="observe",
                required_capabilities=("read", ""),
            )

    def test_duplicate_capabilities_are_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterOperation(
                name="observe",
                required_capabilities=("read", "read"),
            )

    def test_invalid_capability_container_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterOperation(
                name="observe",
                required_capabilities="read",
            )

    def test_operation_is_immutable(self):
        operation = AdapterOperation(name="observe")

        with self.assertRaises(FrozenInstanceError):
            operation.name = "execute"

    def test_to_dict_returns_expected_declaration(self):
        operation = AdapterOperation(
            name="observe",
            required_capabilities=("read", "inspect"),
            description="Observation.",
        )

        self.assertEqual(
            operation.to_dict(),
            {
                "name": "observe",
                "required_capabilities": ["read", "inspect"],
                "description": "Observation.",
            },
        )


class TestAdapterDescriptor(unittest.TestCase):
    """Tests for adapter descriptor validation and serialization."""

    def setUp(self):
        self.operations = (
            AdapterOperation(name="observe"),
            AdapterOperation(
                name="execute",
                required_capabilities=("execute",),
            ),
        )

    def make_descriptor(self, **overrides):
        values = {
            "identifier": "test.adapter",
            "runtime": "test-runtime",
            "version": "1.0.0",
            "operations": self.operations,
        }
        values.update(overrides)
        return AdapterDescriptor(**values)

    def test_valid_descriptor(self):
        descriptor = self.make_descriptor()

        self.assertEqual(
            descriptor.identifier,
            "test.adapter",
        )
        self.assertEqual(
            descriptor.runtime,
            "test-runtime",
        )
        self.assertEqual(descriptor.version, "1.0.0")
        self.assertEqual(
            descriptor.schema_version,
            ADAPTER_SCHEMA_VERSION,
        )

    def test_invalid_identifier_is_rejected(self):
        for identifier in ("", " ", " test.adapter", "test.adapter "):
            with self.subTest(identifier=identifier):
                with self.assertRaises(AdapterValidationError):
                    self.make_descriptor(identifier=identifier)

    def test_invalid_runtime_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(runtime="")

    def test_invalid_version_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(version="")

    def test_non_string_description_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(description=123)

    def test_unsupported_schema_version_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(schema_version=2)

    def test_boolean_schema_version_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(schema_version=True)

    def test_invalid_operations_container_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(operations="observe")

    def test_invalid_operation_instance_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(
                operations=(AdapterOperation(name="observe"), "execute")
            )

    def test_duplicate_operation_names_are_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.make_descriptor(
                operations=(
                    AdapterOperation(name="observe"),
                    AdapterOperation(name="observe"),
                )
            )

    def test_operations_are_normalized_to_tuple(self):
        descriptor = self.make_descriptor(
            operations=list(self.operations)
        )

        self.assertIsInstance(descriptor.operations, tuple)

    def test_descriptor_is_immutable(self):
        descriptor = self.make_descriptor()

        with self.assertRaises(FrozenInstanceError):
            descriptor.identifier = "changed"

    def test_get_declared_operation(self):
        descriptor = self.make_descriptor()

        operation = descriptor.get_operation("execute")

        self.assertEqual(operation.name, "execute")
        self.assertEqual(
            operation.required_capabilities,
            ("execute",),
        )

    def test_get_undeclared_operation_is_rejected(self):
        descriptor = self.make_descriptor()

        with self.assertRaises(UndeclaredOperationError):
            descriptor.get_operation("unknown")

    def test_invalid_operation_lookup_is_rejected(self):
        descriptor = self.make_descriptor()

        with self.assertRaises(AdapterValidationError):
            descriptor.get_operation("")

    def test_descriptor_serialization(self):
        descriptor = self.make_descriptor()

        serialized = descriptor.to_dict()

        self.assertEqual(
            serialized["schema_version"],
            ADAPTER_SCHEMA_VERSION,
        )
        self.assertEqual(
            serialized["identifier"],
            "test.adapter",
        )
        self.assertEqual(
            [item["name"] for item in serialized["operations"]],
            ["observe", "execute"],
        )

    def test_canonical_json_is_deterministic(self):
        first = self.make_descriptor()
        second = self.make_descriptor(
            operations=list(self.operations)
        )

        self.assertEqual(
            first.canonical_json(),
            second.canonical_json(),
        )

    def test_canonical_json_has_sorted_object_keys(self):
        descriptor = self.make_descriptor()

        serialized = descriptor.canonical_json()

        self.assertLess(
            serialized.index('"identifier"'),
            serialized.index('"operations"'),
        )
        self.assertLess(
            serialized.index('"operations"'),
            serialized.index('"runtime"'),
        )


class TestAdapterRequest(unittest.TestCase):
    """Tests for immutable, JSON-compatible adapter requests."""

    def test_valid_request(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={"subject": "example"},
        )

        self.assertEqual(request.adapter_id, "test.adapter")
        self.assertEqual(request.operation, "observe")
        self.assertEqual(
            dict(request.payload),
            {"subject": "example"},
        )

    def test_request_payload_is_immutable(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={
                "subject": "example",
                "metadata": {"source": "test"},
            },
        )

        with self.assertRaises(TypeError):
            request.payload["subject"] = "changed"

        with self.assertRaises(TypeError):
            request.payload["metadata"]["source"] = "changed"

    def test_request_is_independent_of_original_payload(self):
        original = {
            "subject": "example",
            "items": [1, 2, 3],
        }

        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload=original,
        )

        original["subject"] = "changed"
        original["items"].append(4)

        self.assertEqual(
            request.to_dict()["payload"],
            {
                "subject": "example",
                "items": [1, 2, 3],
            },
        )

    def test_nested_lists_are_normalized_to_tuples(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={"items": [1, 2, [3, 4]]},
        )

        self.assertEqual(
            request.payload["items"],
            (1, 2, (3, 4)),
        )

    def test_empty_payload_is_valid(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={},
        )

        self.assertEqual(request.to_dict()["payload"], {})

    def test_invalid_adapter_identifier_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterRequest(
                adapter_id="",
                operation="observe",
                payload={},
            )

    def test_invalid_operation_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterRequest(
                adapter_id="test.adapter",
                operation="",
                payload={},
            )

    def test_non_mapping_payload_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterRequest(
                adapter_id="test.adapter",
                operation="observe",
                payload=[1, 2, 3],
            )

    def test_non_string_payload_key_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterRequest(
                adapter_id="test.adapter",
                operation="observe",
                payload={1: "invalid"},
            )

    def test_unsupported_payload_type_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterRequest(
                adapter_id="test.adapter",
                operation="observe",
                payload={"value": object()},
            )

    def test_non_finite_float_is_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(AdapterValidationError):
                    AdapterRequest(
                        adapter_id="test.adapter",
                        operation="observe",
                        payload={"value": value},
                    )

    def test_cyclic_mapping_is_rejected(self):
        payload = {}
        payload["self"] = payload

        with self.assertRaises(AdapterValidationError):
            AdapterRequest(
                adapter_id="test.adapter",
                operation="observe",
                payload=payload,
            )

    def test_cyclic_sequence_is_rejected(self):
        payload = []
        payload.append(payload)

        with self.assertRaises(AdapterValidationError):
            AdapterRequest(
                adapter_id="test.adapter",
                operation="observe",
                payload={"items": payload},
            )

    def test_to_dict_returns_independent_data(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={"items": [1, 2]},
        )

        exported = request.to_dict()
        exported["payload"]["items"].append(3)

        self.assertEqual(
            request.to_dict()["payload"]["items"],
            [1, 2],
        )

    def test_canonical_json_is_deterministic(self):
        first = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={"b": 2, "a": 1},
        )
        second = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={"a": 1, "b": 2},
        )

        self.assertEqual(
            first.canonical_json(),
            second.canonical_json(),
        )


class TestAdapterResponse(unittest.TestCase):
    """Tests for immutable adapter responses."""

    def test_valid_response(self):
        response = AdapterResponse(
            adapter_id="test.adapter",
            operation="observe",
            payload={"result": "success"},
        )

        self.assertEqual(
            response.adapter_id,
            "test.adapter",
        )
        self.assertEqual(response.operation, "observe")
        self.assertEqual(
            response.to_dict()["payload"],
            {"result": "success"},
        )

    def test_response_payload_is_immutable(self):
        response = AdapterResponse(
            adapter_id="test.adapter",
            operation="observe",
            payload={"metadata": {"source": "runtime"}},
        )

        with self.assertRaises(TypeError):
            response.payload["metadata"]["source"] = "changed"

    def test_response_is_independent_of_original_payload(self):
        original = {"result": "success"}

        response = AdapterResponse(
            adapter_id="test.adapter",
            operation="observe",
            payload=original,
        )

        original["result"] = "changed"

        self.assertEqual(
            response.payload["result"],
            "success",
        )

    def test_non_mapping_response_payload_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterResponse(
                adapter_id="test.adapter",
                operation="observe",
                payload=["invalid"],
            )

    def test_invalid_response_identity_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            AdapterResponse(
                adapter_id="",
                operation="observe",
                payload={},
            )

    def test_response_serialization(self):
        response = AdapterResponse(
            adapter_id="test.adapter",
            operation="observe",
            payload={"items": [1, 2]},
        )

        self.assertEqual(
            response.to_dict(),
            {
                "adapter_id": "test.adapter",
                "operation": "observe",
                "payload": {"items": [1, 2]},
            },
        )

    def test_canonical_json_is_deterministic(self):
        first = AdapterResponse(
            adapter_id="test.adapter",
            operation="observe",
            payload={"b": 2, "a": 1},
        )
        second = AdapterResponse(
            adapter_id="test.adapter",
            operation="observe",
            payload={"a": 1, "b": 2},
        )

        self.assertEqual(
            first.canonical_json(),
            second.canonical_json(),
        )


class TestRuntimeAdapter(unittest.TestCase):
    """Tests for runtime adapter execution boundaries."""

    def setUp(self):
        self.descriptor = AdapterDescriptor(
            identifier="test.adapter",
            runtime="test-runtime",
            version="1.0.0",
            operations=(
                AdapterOperation(name="observe"),
                AdapterOperation(name="execute"),
                AdapterOperation(name="fail"),
                AdapterOperation(name="contract_error"),
                AdapterOperation(name="invalid_result"),
            ),
        )
        self.adapter = EchoAdapter(self.descriptor)

    def test_adapter_requires_descriptor(self):
        with self.assertRaises(AdapterValidationError):
            EchoAdapter(None)

    def test_descriptor_is_exposed(self):
        self.assertIs(
            self.adapter.descriptor,
            self.descriptor,
        )

    def test_identifier_matches_descriptor(self):
        self.assertEqual(
            self.adapter.identifier,
            self.descriptor.identifier,
        )

    def test_supports_declared_operation(self):
        self.assertTrue(self.adapter.supports("observe"))

    def test_supports_undeclared_operation(self):
        self.assertFalse(self.adapter.supports("unknown"))

    def test_supports_invalid_operation_rejects_input(self):
        with self.assertRaises(AdapterValidationError):
            self.adapter.supports("")

    def test_declared_operation_executes(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={"subject": "example"},
        )

        response = self.adapter.execute(request)

        self.assertIsInstance(response, AdapterResponse)
        self.assertEqual(
            response.adapter_id,
            "test.adapter",
        )
        self.assertEqual(response.operation, "observe")
        self.assertEqual(
            response.payload["received"],
            {"subject": "example"},
        )

    def test_request_adapter_identity_must_match(self):
        request = AdapterRequest(
            adapter_id="another.adapter",
            operation="observe",
            payload={},
        )

        with self.assertRaises(AdapterValidationError):
            self.adapter.execute(request)

    def test_non_request_input_is_rejected(self):
        with self.assertRaises(AdapterValidationError):
            self.adapter.execute({"operation": "observe"})

    def test_undeclared_operation_is_rejected(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="unknown",
            payload={},
        )

        with self.assertRaises(UndeclaredOperationError):
            self.adapter.execute(request)

    def test_runtime_exception_is_wrapped(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="fail",
            payload={},
        )

        with self.assertRaises(AdapterExecutionError) as context:
            self.adapter.execute(request)

        self.assertIsInstance(
            context.exception.__cause__,
            ValueError,
        )
        self.assertEqual(
            str(context.exception.__cause__),
            "Simulated runtime failure.",
        )

    def test_adapter_contract_exception_is_not_wrapped(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="contract_error",
            payload={},
        )

        with self.assertRaises(AdapterValidationError):
            self.adapter.execute(request)

    def test_non_mapping_result_is_rejected(self):
        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="invalid_result",
            payload={},
        )

        with self.assertRaises(AdapterValidationError):
            self.adapter.execute(request)

    def test_default_operation_implementation_is_not_implemented(self):
        class IncompleteAdapter(RuntimeAdapter):
            pass

        adapter = IncompleteAdapter(self.descriptor)

        request = AdapterRequest(
            adapter_id="test.adapter",
            operation="observe",
            payload={},
        )

        with self.assertRaises(AdapterExecutionError) as context:
            adapter.execute(request)

        self.assertIsInstance(
            context.exception.__cause__,
            NotImplementedError,
        )

    def test_execution_does_not_authorize_capabilities(self):
        operation = AdapterOperation(
            name="execute",
            required_capabilities=("admin.execute",),
        )
        descriptor = AdapterDescriptor(
            identifier="restricted.adapter",
            runtime="test-runtime",
            version="1.0.0",
            operations=(operation,),
        )
        adapter = EchoAdapter(descriptor)

        request = AdapterRequest(
            adapter_id="restricted.adapter",
            operation="execute",
            payload={},
        )

        # Capability references are declarative only.
        # The adapter does not independently grant or verify them.
        response = adapter.execute(request)

        self.assertEqual(response.operation, "execute")
        self.assertEqual(
            descriptor.get_operation(
                "execute"
            ).required_capabilities,
            ("admin.execute",),
        )


class TestAdapterRegistry(unittest.TestCase):
    """Tests for explicit and deterministic adapter registration."""

    def make_adapter(self, identifier):
        descriptor = AdapterDescriptor(
            identifier=identifier,
            runtime="test-runtime",
            version="1.0.0",
            operations=(
                AdapterOperation(name="observe"),
            ),
        )
        return EchoAdapter(descriptor)

    def test_empty_registry(self):
        registry = AdapterRegistry()

        self.assertEqual(len(registry), 0)
        self.assertEqual(registry.identifiers(), ())
        self.assertEqual(registry.descriptors(), ())

    def test_initial_adapters_are_registered(self):
        first = self.make_adapter("adapter.one")
        second = self.make_adapter("adapter.two")

        registry = AdapterRegistry((first, second))

        self.assertEqual(len(registry), 2)
        self.assertTrue(registry.contains("adapter.one"))
        self.assertTrue(registry.contains("adapter.two"))

    def test_register_adapter(self):
        registry = AdapterRegistry()
        adapter = self.make_adapter("adapter.one")

        registry.register(adapter)

        self.assertEqual(len(registry), 1)
        self.assertIs(
            registry.get("adapter.one"),
            adapter,
        )

    def test_only_runtime_adapter_instances_can_be_registered(self):
        registry = AdapterRegistry()

        with self.assertRaises(AdapterValidationError):
            registry.register(object())

    def test_duplicate_registration_is_rejected(self):
        registry = AdapterRegistry()
        registry.register(self.make_adapter("adapter.one"))

        with self.assertRaises(DuplicateAdapterError):
            registry.register(self.make_adapter("adapter.one"))

        self.assertEqual(len(registry), 1)

    def test_get_unknown_adapter_is_rejected(self):
        registry = AdapterRegistry()

        with self.assertRaises(UnknownAdapterError):
            registry.get("unknown.adapter")

    def test_unregister_adapter(self):
        registry = AdapterRegistry()
        adapter = self.make_adapter("adapter.one")
        registry.register(adapter)

        removed = registry.unregister("adapter.one")

        self.assertIs(removed, adapter)
        self.assertEqual(len(registry), 0)
        self.assertFalse(registry.contains("adapter.one"))

    def test_unregister_unknown_adapter_is_rejected(self):
        registry = AdapterRegistry()

        with self.assertRaises(UnknownAdapterError):
            registry.unregister("unknown.adapter")

    def test_contains_unknown_adapter(self):
        registry = AdapterRegistry()

        self.assertFalse(registry.contains("unknown.adapter"))

    def test_contains_non_string_returns_false(self):
        registry = AdapterRegistry()

        self.assertFalse(registry.contains(None))
        self.assertFalse(registry.contains(123))

    def test_contains_invalid_string_is_rejected(self):
        registry = AdapterRegistry()

        with self.assertRaises(AdapterValidationError):
            registry.contains(" ")

    def test_identifiers_are_sorted(self):
        registry = AdapterRegistry(
            (
                self.make_adapter("adapter.z"),
                self.make_adapter("adapter.a"),
                self.make_adapter("adapter.m"),
            )
        )

        self.assertEqual(
            registry.identifiers(),
            (
                "adapter.a",
                "adapter.m",
                "adapter.z",
            ),
        )

    def test_registration_order_does_not_change_enumeration(self):
        first = AdapterRegistry(
            (
                self.make_adapter("adapter.b"),
                self.make_adapter("adapter.a"),
            )
        )
        second = AdapterRegistry(
            (
                self.make_adapter("adapter.a"),
                self.make_adapter("adapter.b"),
            )
        )

        self.assertEqual(
            first.identifiers(),
            second.identifiers(),
        )

        self.assertEqual(
            [item.to_dict() for item in first.descriptors()],
            [item.to_dict() for item in second.descriptors()],
        )

    def test_descriptors_are_sorted(self):
        registry = AdapterRegistry(
            (
                self.make_adapter("adapter.z"),
                self.make_adapter("adapter.a"),
            )
        )

        self.assertEqual(
            tuple(item.identifier for item in registry.descriptors()),
            ("adapter.a", "adapter.z"),
        )

    def test_snapshot_is_immutable(self):
        registry = AdapterRegistry()
        registry.register(self.make_adapter("adapter.one"))

        snapshot = registry.snapshot()

        with self.assertRaises(TypeError):
            snapshot["adapter.two"] = self.make_adapter(
                "adapter.two"
            ).descriptor

    def test_snapshot_is_independent_of_registry_mutations(self):
        registry = AdapterRegistry()
        registry.register(self.make_adapter("adapter.one"))

        snapshot = registry.snapshot()

        registry.register(self.make_adapter("adapter.two"))
        registry.unregister("adapter.one")

        self.assertEqual(
            tuple(snapshot),
            ("adapter.one",),
        )
        self.assertEqual(
            registry.identifiers(),
            ("adapter.two",),
        )

    def test_initial_duplicate_adapters_are_rejected(self):
        first = self.make_adapter("adapter.one")
        second = self.make_adapter("adapter.one")

        with self.assertRaises(DuplicateAdapterError):
            AdapterRegistry((first, second))

    def test_registry_lookup_after_unregister_and_reregister(self):
        registry = AdapterRegistry()

        original = self.make_adapter("adapter.one")
        replacement = self.make_adapter("adapter.one")

        registry.register(original)
        registry.unregister("adapter.one")
        registry.register(replacement)

        self.assertIs(
            registry.get("adapter.one"),
            replacement,
        )


class TestConcurrentAdapterRegistration(unittest.TestCase):
    """Tests for thread-safe registration and deterministic state."""

    def test_concurrent_unique_registrations(self):
        registry = AdapterRegistry()
        identifiers = [
            f"adapter.{index:03d}"
            for index in range(32)
        ]

        adapters = [
            TestAdapterRegistry().make_adapter(identifier)
            for identifier in identifiers
        ]

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(registry.register, adapters))

        self.assertEqual(len(registry), len(identifiers))
        self.assertEqual(
            registry.identifiers(),
            tuple(sorted(identifiers)),
        )

    def test_concurrent_duplicate_registration_has_one_winner(self):
        registry = AdapterRegistry()
        worker_count = 16
        barrier = Barrier(worker_count)

        adapters = [
            TestAdapterRegistry().make_adapter("adapter.shared")
            for _ in range(worker_count)
        ]

        def register(adapter):
            barrier.wait()

            try:
                registry.register(adapter)
                return "registered"
            except DuplicateAdapterError:
                return "duplicate"

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(executor.map(register, adapters))

        self.assertEqual(results.count("registered"), 1)
        self.assertEqual(results.count("duplicate"), worker_count - 1)
        self.assertEqual(len(registry), 1)
        self.assertEqual(
            registry.identifiers(),
            ("adapter.shared",),
        )


if __name__ == "__main__":
    unittest.main()
