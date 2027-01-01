
"""
Runtime adapter contracts for Hermes Epistemic.

This module defines the boundary between Hermes Epistemic and
external agent runtimes.

Adapters expose explicitly declared operations through a narrow,
validated interface. The registry manages adapter declarations
and deterministic lookup.

The module does not:

    - Import or modify Hermes Agent internals.
    - Discover runtime capabilities automatically.
    - Grant execution authority.
    - Establish runtime trust or authenticity.
    - Verify the truth or reliability of runtime outputs.
    - Execute undeclared operations.
    - Persist adapter registrations.

An adapter declaration describes an integration contract.
It does not prove that the corresponding runtime is available,
trusted, authorized, or operational.

The implementation uses only the Python standard library.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from typing import Any
import json


ADAPTER_SCHEMA_VERSION = 1


class AdapterError(ValueError):
    """Base exception for runtime adapter contract failures."""


class AdapterValidationError(AdapterError):
    """Raised when an adapter declaration or invocation is invalid."""


class DuplicateAdapterError(AdapterError):
    """Raised when an adapter identifier is already registered."""


class UnknownAdapterError(AdapterError):
    """Raised when an adapter identifier is not registered."""


class UndeclaredOperationError(AdapterError):
    """Raised when an adapter is asked to execute an undeclared operation."""


class AdapterExecutionError(RuntimeError):
    """Raised when an adapter operation fails during execution."""


def _validate_identifier(value: Any, field: str) -> str:
    """Validate a stable, non-empty identifier."""
    if not isinstance(value, str):
        raise AdapterValidationError(
            f"{field} must be a string."
        )

    if not value or not value.strip():
        raise AdapterValidationError(
            f"{field} must not be empty."
        )

    if value != value.strip():
        raise AdapterValidationError(
            f"{field} must not contain surrounding whitespace."
        )

    return value


def _freeze_json_value(value: Any, path: str = "$") -> Any:
    """
    Normalize JSON-compatible data into immutable Python values.

    Dictionaries become mapping proxies and lists become tuples.
    Unsupported values, non-finite floats, and cyclic structures
    are rejected.
    """
    return _freeze_json_value_inner(value, path, set())


def _freeze_json_value_inner(
    value: Any,
    path: str,
    active: set[int],
) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise AdapterValidationError(
                f"{path} contains a non-finite number."
            )
        return value

    if isinstance(value, Mapping):
        identity = id(value)

        if identity in active:
            raise AdapterValidationError(
                f"{path} contains a cyclic mapping."
            )

        active.add(identity)

        try:
            normalized: dict[str, Any] = {}

            for key, item in value.items():
                if not isinstance(key, str):
                    raise AdapterValidationError(
                        f"{path} contains a non-string object key."
                    )

                normalized[key] = _freeze_json_value_inner(
                    item,
                    f"{path}.{key}",
                    active,
                )

            return MappingProxyType(normalized)

        finally:
            active.remove(identity)

    if isinstance(value, (list, tuple)):
        identity = id(value)

        if identity in active:
            raise AdapterValidationError(
                f"{path} contains a cyclic sequence."
            )

        active.add(identity)

        try:
            return tuple(
                _freeze_json_value_inner(
                    item,
                    f"{path}[{index}]",
                    active,
                )
                for index, item in enumerate(value)
            )

        finally:
            active.remove(identity)

    raise AdapterValidationError(
        f"{path} contains unsupported type "
        f"{type(value).__name__}."
    )


def _thaw_json_value(value: Any) -> Any:
    """Convert immutable normalized JSON values to ordinary JSON data."""
    if isinstance(value, Mapping):
        return {
            key: _thaw_json_value(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return [
            _thaw_json_value(item)
            for item in value
        ]

    return value


def _canonical_json(value: Any) -> str:
    """Serialize JSON-compatible values deterministically."""
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AdapterValidationError(
            "Value cannot be serialized as canonical JSON."
        ) from exc


@dataclass(frozen=True, slots=True)
class AdapterOperation:
    """
    Immutable declaration of one operation exposed by an adapter.

    required_capabilities are declarative references. This class
    does not validate or grant those capabilities.
    """

    name: str
    required_capabilities: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        _validate_identifier(self.name, "operation name")

        if not isinstance(self.description, str):
            raise AdapterValidationError(
                "Operation description must be a string."
            )

        if not isinstance(self.required_capabilities, (tuple, list)):
            raise AdapterValidationError(
                "Required capabilities must be a sequence."
            )

        normalized = tuple(
            _validate_identifier(
                capability,
                "required capability",
            )
            for capability in self.required_capabilities
        )

        if len(set(normalized)) != len(normalized):
            raise AdapterValidationError(
                "Required capabilities must be unique."
            )

        object.__setattr__(
            self,
            "required_capabilities",
            normalized,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "required_capabilities": list(
                self.required_capabilities
            ),
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class AdapterDescriptor:
    """
    Immutable declaration describing a runtime adapter.

    The descriptor contains identity, version, runtime association,
    and the operations exposed through the adapter.

    It does not assert that the runtime is trustworthy or available.
    """

    identifier: str
    runtime: str
    version: str
    operations: tuple[AdapterOperation, ...]
    description: str = ""
    schema_version: int = ADAPTER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_identifier(
            self.identifier,
            "adapter identifier",
        )
        _validate_identifier(
            self.runtime,
            "runtime identifier",
        )
        _validate_identifier(
            self.version,
            "adapter version",
        )

        if not isinstance(self.description, str):
            raise AdapterValidationError(
                "Adapter description must be a string."
            )

        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != ADAPTER_SCHEMA_VERSION
        ):
            raise AdapterValidationError(
                "Unsupported adapter schema version."
            )

        if not isinstance(self.operations, (tuple, list)):
            raise AdapterValidationError(
                "Adapter operations must be a sequence."
            )

        normalized_operations: list[AdapterOperation] = []

        for operation in self.operations:
            if not isinstance(operation, AdapterOperation):
                raise AdapterValidationError(
                    "Every operation must be an AdapterOperation."
                )

            normalized_operations.append(operation)

        names = [
            operation.name
            for operation in normalized_operations
        ]

        if len(names) != len(set(names)):
            raise AdapterValidationError(
                "Adapter operation names must be unique."
            )

        object.__setattr__(
            self,
            "operations",
            tuple(normalized_operations),
        )

    def get_operation(
        self,
        operation_name: str,
    ) -> AdapterOperation:
        """Return a declared operation by name."""
        _validate_identifier(
            operation_name,
            "operation name",
        )

        for operation in self.operations:
            if operation.name == operation_name:
                return operation

        raise UndeclaredOperationError(
            f"Operation {operation_name!r} is not declared "
            f"by adapter {self.identifier!r}."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "identifier": self.identifier,
            "runtime": self.runtime,
            "version": self.version,
            "description": self.description,
            "operations": [
                operation.to_dict()
                for operation in self.operations
            ],
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class AdapterRequest:
    """
    Immutable request crossing the runtime adapter boundary.

    The request identifies the adapter, operation, and request
    payload. It does not contain an authorization grant.
    """

    adapter_id: str
    operation: str
    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_identifier(
            self.adapter_id,
            "adapter identifier",
        )
        _validate_identifier(
            self.operation,
            "operation name",
        )

        if not isinstance(self.payload, Mapping):
            raise AdapterValidationError(
                "Request payload must be a mapping."
            )

        frozen = _freeze_json_value(self.payload)

        if not isinstance(frozen, Mapping):
            raise AdapterValidationError(
                "Request payload must normalize to an object."
            )

        object.__setattr__(self, "payload", frozen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "operation": self.operation,
            "payload": _thaw_json_value(self.payload),
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class AdapterResponse:
    """
    Immutable response returned across the runtime adapter boundary.

    The response records the adapter and operation that produced it.
    It does not establish output correctness or semantic validity.
    """

    adapter_id: str
    operation: str
    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_identifier(
            self.adapter_id,
            "adapter identifier",
        )
        _validate_identifier(
            self.operation,
            "operation name",
        )

        if not isinstance(self.payload, Mapping):
            raise AdapterValidationError(
                "Response payload must be a mapping."
            )

        frozen = _freeze_json_value(self.payload)

        if not isinstance(frozen, Mapping):
            raise AdapterValidationError(
                "Response payload must normalize to an object."
            )

        object.__setattr__(self, "payload", frozen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "operation": self.operation,
            "payload": _thaw_json_value(self.payload),
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


class RuntimeAdapter:
    """
    Base class for runtime-facing adapters.

    Subclasses provide the operation implementation through
    execute_operation().

    The public execute() method validates the request against the
    descriptor before delegating to the implementation.

    Authorization must be performed by the surrounding verification
    and bridge layers. This base class does not grant authority.
    """

    def __init__(self, descriptor: AdapterDescriptor) -> None:
        if not isinstance(descriptor, AdapterDescriptor):
            raise AdapterValidationError(
                "Runtime adapter requires an AdapterDescriptor."
            )

        self._descriptor = descriptor

    @property
    def descriptor(self) -> AdapterDescriptor:
        return self._descriptor

    @property
    def identifier(self) -> str:
        return self._descriptor.identifier

    def supports(self, operation_name: str) -> bool:
        """Return whether the operation is explicitly declared."""
        try:
            self._descriptor.get_operation(operation_name)
        except UndeclaredOperationError:
            return False

        return True

    def execute(
        self,
        request: AdapterRequest,
    ) -> AdapterResponse:
        """
        Validate and execute a declared operation.

        Exceptions raised by the implementation are wrapped in
        AdapterExecutionError. Adapter contract errors remain
        distinguishable and are propagated unchanged.
        """
        if not isinstance(request, AdapterRequest):
            raise AdapterValidationError(
                "Execution requires an AdapterRequest."
            )

        if request.adapter_id != self.identifier:
            raise AdapterValidationError(
                "Request adapter identifier does not match "
                "the executing adapter."
            )

        operation = self._descriptor.get_operation(
            request.operation
        )

        try:
            result = self.execute_operation(
                operation,
                request.payload,
            )
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterExecutionError(
                f"Adapter {self.identifier!r} failed "
                f"operation {operation.name!r}."
            ) from exc

        if not isinstance(result, Mapping):
            raise AdapterValidationError(
                "Adapter implementation must return a mapping."
            )

        return AdapterResponse(
            adapter_id=self.identifier,
            operation=operation.name,
            payload=result,
        )

    def execute_operation(
        self,
        operation: AdapterOperation,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """
        Implement an explicitly declared operation.

        Subclasses must override this method.
        """
        raise NotImplementedError(
            "Runtime adapters must implement execute_operation()."
        )


class AdapterRegistry:
    """
    Thread-safe registry of explicitly registered runtime adapters.

    Registration order is not exposed as a semantic property.
    Enumeration is sorted by adapter identifier.

    The registry does not perform runtime discovery, execution,
    authorization, or trust evaluation.
    """

    def __init__(
        self,
        adapters: Iterable[RuntimeAdapter] = (),
    ) -> None:
        self._lock = RLock()
        self._adapters: dict[str, RuntimeAdapter] = {}

        for adapter in adapters:
            self.register(adapter)

    def register(
        self,
        adapter: RuntimeAdapter,
    ) -> None:
        """Register an adapter under its declared identifier."""
        if not isinstance(adapter, RuntimeAdapter):
            raise AdapterValidationError(
                "Only RuntimeAdapter instances may be registered."
            )

        identifier = adapter.identifier

        with self._lock:
            if identifier in self._adapters:
                raise DuplicateAdapterError(
                    f"Adapter {identifier!r} is already registered."
                )

            self._adapters[identifier] = adapter

    def unregister(
        self,
        adapter_id: str,
    ) -> RuntimeAdapter:
        """Remove and return a registered adapter."""
        _validate_identifier(
            adapter_id,
            "adapter identifier",
        )

        with self._lock:
            try:
                return self._adapters.pop(adapter_id)
            except KeyError as exc:
                raise UnknownAdapterError(
                    f"Adapter {adapter_id!r} is not registered."
                ) from exc

    def get(
        self,
        adapter_id: str,
    ) -> RuntimeAdapter:
        """Return a registered adapter by identifier."""
        _validate_identifier(
            adapter_id,
            "adapter identifier",
        )

        with self._lock:
            try:
                return self._adapters[adapter_id]
            except KeyError as exc:
                raise UnknownAdapterError(
                    f"Adapter {adapter_id!r} is not registered."
                ) from exc

    def contains(self, adapter_id: str) -> bool:
        """Return whether an adapter identifier is registered."""
        _validate_identifier(
            adapter_id,
            "adapter identifier",
        )

        with self._lock:
            return adapter_id in self._adapters

    def identifiers(self) -> tuple[str, ...]:
        """Return registered adapter identifiers in sorted order."""
        with self._lock:
            return tuple(sorted(self._adapters))

    def descriptors(self) -> tuple[AdapterDescriptor, ...]:
        """Return registered descriptors in deterministic order."""
        with self._lock:
            return tuple(
                self._adapters[identifier].descriptor
                for identifier in sorted(self._adapters)
            )

    def snapshot(self) -> Mapping[str, AdapterDescriptor]:
        """
        Return an immutable snapshot of registered descriptors.

        The snapshot is independent of later registry mutations.
        """
        with self._lock:
            snapshot = {
                identifier: self._adapters[identifier].descriptor
                for identifier in sorted(self._adapters)
            }

        return MappingProxyType(snapshot)

    def __len__(self) -> int:
        with self._lock:
            return len(self._adapters)

    def __contains__(self, adapter_id: object) -> bool:
        if not isinstance(adapter_id, str):
            return False

        with self._lock:
            return adapter_id in self._adapters
