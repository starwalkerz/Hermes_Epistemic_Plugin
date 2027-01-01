
"""
Observation records and SourceKernel integration for Hermes Epistemic.

This module defines immutable snapshots of external sources and
their acquired observations.

SourceKernel remains an optional integration dependency.

The bridge preserves the distinction between:

    - External source identity.
    - Source provider identity.
    - Adapter identity.
    - Acquisition operation.
    - Observation identity.
    - Recorded observation value.
    - Acquisition provenance.

Source registration does not establish source availability.

Adapter capability declarations do not establish authorization.

Observation provenance records acquisition circumstances.
It does not establish the truth or reliability of acquired data.

Design guarantees:

    - Immutable source snapshots.
    - Immutable observation records.
    - Strict JSON-compatible value normalization.
    - Timezone-aware retrieval timestamps.
    - Explicit adapter and source identities.
    - Optional SourceKernel structural validation.
    - Optional adapter provenance validation.
    - Deterministic source fingerprints.
    - Deterministic observation fingerprints.
    - No implicit source acquisition.
    - No implicit source trust.

The module uses only the Python standard library and the
Hermes Epistemic foundational primitives during ordinary use.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .primitives import (
    FrozenJson,
    FrozenObject,
    canonical_json,
    freeze_json,
    json_fingerprint,
    thaw_json,
)


__all__ = [
    "ObservationError",
    "SourceKernelIntegrationError",
    "SourceRecord",
    "SourceDescriptorRecord",
    "ObservationRecord",
]


class ObservationError(ValueError):
    """Base exception for invalid observation records."""


class SourceKernelIntegrationError(ObservationError):
    """Raised when SourceKernel integration cannot be completed."""


def _require_string(
    value: object,
    field_name: str,
) -> str:
    """Require a non-empty string without normalizing its value."""

    if not isinstance(value, str):
        raise ObservationError(
            f"{field_name} must be a string."
        )

    if not value.strip():
        raise ObservationError(
            f"{field_name} must not be empty."
        )

    return value


def _optional_string(
    value: object,
    field_name: str,
) -> str | None:
    """Validate an optional non-empty string."""

    if value is None:
        return None

    return _require_string(value, field_name)


def _freeze_optional_object(
    value: object,
    field_name: str,
) -> FrozenObject | None:
    """Freeze optional object metadata."""

    if value is None:
        return None

    if not isinstance(value, dict) and not hasattr(
        value,
        "items",
    ):
        raise ObservationError(
            f"{field_name} must be a mapping or None."
        )

    try:
        frozen = freeze_json(value)
    except (TypeError, ValueError) as error:
        raise ObservationError(
            f"{field_name} cannot be represented as JSON."
        ) from error

    if not isinstance(frozen, FrozenObject):
        raise ObservationError(
            f"{field_name} must normalize to a JSON object."
        )

    return frozen


def _freeze_value(
    value: object,
    field_name: str,
) -> FrozenJson:
    """Normalize an arbitrary observation value into FrozenJson."""

    try:
        return freeze_json(value)
    except (TypeError, ValueError) as error:
        raise ObservationError(
            f"{field_name} cannot be represented as JSON."
        ) from error


def _validate_timestamp(
    value: object,
) -> datetime:
    """Require a timezone-aware datetime."""

    if not isinstance(value, datetime):
        raise ObservationError(
            "retrieved_at must be a datetime."
        )

    if value.tzinfo is None:
        raise ObservationError(
            "retrieved_at must be timezone-aware."
        )

    try:
        offset = value.utcoffset()
    except Exception as error:
        raise ObservationError(
            "retrieved_at has an invalid UTC offset."
        ) from error

    if offset is None:
        raise ObservationError(
            "retrieved_at must have a valid UTC offset."
        )

    return value


def _timestamp_to_string(value: datetime) -> str:
    """Normalize a timestamp to UTC ISO 8601 representation."""

    normalized = value.astimezone(timezone.utc)

    return (
        normalized
        .isoformat()
        .replace("+00:00", "Z")
    )


def _normalize_parents(
    values: object,
) -> tuple[str, ...]:
    """Validate parent observation references."""

    if not isinstance(values, tuple):
        raise ObservationError(
            "parents must be an immutable tuple."
        )

    return tuple(
        _require_string(
            value,
            "parent observation identifier",
        )
        for value in values
    )


@dataclass(frozen=True, slots=True)
class SourceRecord:
    """
    Immutable snapshot of a SourceKernel Source.

    source_id:
        Stable identity assigned to the external source.

    provider:
        Provider or source implementation identifier.

    name:
        Human-readable source name.

    endpoint:
        Optional source resource location.

    description:
        Optional source description.

    metadata:
        Optional immutable JSON metadata.

    The snapshot preserves source declarations without
    implying source availability, authority, or trust.
    """

    source_id: str
    provider: str
    name: str
    endpoint: str | None = None
    description: str | None = None
    metadata: FrozenObject | None = None

    def __post_init__(self) -> None:

        object.__setattr__(
            self,
            "source_id",
            _require_string(
                self.source_id,
                "source_id",
            ),
        )

        object.__setattr__(
            self,
            "provider",
            _require_string(
                self.provider,
                "provider",
            ),
        )

        object.__setattr__(
            self,
            "name",
            _require_string(
                self.name,
                "name",
            ),
        )

        object.__setattr__(
            self,
            "endpoint",
            _optional_string(
                self.endpoint,
                "endpoint",
            ),
        )

        object.__setattr__(
            self,
            "description",
            _optional_string(
                self.description,
                "description",
            ),
        )

        object.__setattr__(
            self,
            "metadata",
            _freeze_optional_object(
                self.metadata,
                "source metadata",
            ),
        )

    @classmethod
    def from_source_kernel(
        cls,
        source: object,
    ) -> "SourceRecord":
        """
        Create a snapshot from an actual SourceKernel Source.

        SourceKernel is imported only when this method is called.
        """

        try:
            from source_kernel import Source
        except ImportError as error:
            raise SourceKernelIntegrationError(
                "SourceKernel is required for this operation."
            ) from error

        if not isinstance(source, Source):
            raise SourceKernelIntegrationError(
                "source must be a SourceKernel Source."
            )

        try:
            return cls(
                source_id=source.source_id,
                provider=source.provider,
                name=source.name,
                endpoint=source.endpoint,
                description=source.description,
                metadata=source.metadata,
            )
        except ObservationError as error:
            raise SourceKernelIntegrationError(
                "SourceKernel source could not be snapshotted."
            ) from error

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-compatible source representation."""

        return {
            "source_id": self.source_id,
            "provider": self.provider,
            "name": self.name,
            "endpoint": self.endpoint,
            "description": self.description,
            "metadata": (
                thaw_json(self.metadata)
                if self.metadata is not None
                else None
            ),
        }

    @property
    def fingerprint(self) -> str:
        """Return the deterministic source snapshot fingerprint."""

        return json_fingerprint(self.to_dict())


@dataclass(frozen=True, slots=True)
class SourceDescriptorRecord:
    """
    Immutable snapshot of a SourceKernel SourceDescriptor.

    The descriptor represents declared source characteristics.

    It is kept separate from SourceRecord because source
    identity and adapter implementation descriptions are
    distinct concepts.
    """

    provider: str
    description: str | None = None
    version: str | None = None
    metadata: FrozenObject | None = None

    def __post_init__(self) -> None:

        object.__setattr__(
            self,
            "provider",
            _require_string(
                self.provider,
                "descriptor provider",
            ),
        )

        object.__setattr__(
            self,
            "description",
            _optional_string(
                self.description,
                "descriptor description",
            ),
        )

        object.__setattr__(
            self,
            "version",
            _optional_string(
                self.version,
                "descriptor version",
            ),
        )

        object.__setattr__(
            self,
            "metadata",
            _freeze_optional_object(
                self.metadata,
                "descriptor metadata",
            ),
        )

    @classmethod
    def from_source_kernel(
        cls,
        descriptor: object,
    ) -> "SourceDescriptorRecord":
        """Create a snapshot from a SourceKernel SourceDescriptor."""

        try:
            from source_kernel import SourceDescriptor
        except ImportError as error:
            raise SourceKernelIntegrationError(
                "SourceKernel is required for this operation."
            ) from error

        if not isinstance(descriptor, SourceDescriptor):
            raise SourceKernelIntegrationError(
                "descriptor must be a SourceKernel SourceDescriptor."
            )

        try:
            return cls(
                provider=descriptor.provider,
                description=descriptor.description,
                version=descriptor.version,
                metadata=descriptor.metadata,
            )
        except ObservationError as error:
            raise SourceKernelIntegrationError(
                "SourceKernel descriptor could not be snapshotted."
            ) from error

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-compatible representation."""

        return {
            "provider": self.provider,
            "description": self.description,
            "version": self.version,
            "metadata": (
                thaw_json(self.metadata)
                if self.metadata is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class ObservationRecord:
    """
    Immutable bridge-owned record of a SourceKernel observation.

    source:
        Snapshot of the external Source identity.

    adapter_identifier:
        Identity of the adapter recorded in provenance.

    identifier:
        Stable observation identity.

    operation:
        SourceKernel capability value used during acquisition.

    retrieved_at:
        Time at which the observation was acquired.

    value:
        Immutable acquired JSON-compatible value.

    request:
        Immutable request description, when present.

    parents:
        Explicit references to parent observations.

    context:
        Optional acquisition context.

    descriptor:
        Optional source implementation descriptor.

    This record preserves the observation and its provenance.
    It does not interpret the acquired value or establish truth.
    """

    source: SourceRecord
    adapter_identifier: str
    identifier: str
    operation: str
    retrieved_at: datetime
    value: FrozenJson
    request: FrozenJson = None
    parents: tuple[str, ...] = ()
    context: str | None = None
    descriptor: SourceDescriptorRecord | None = None

    def __post_init__(self) -> None:

        if not isinstance(self.source, SourceRecord):
            raise ObservationError(
                "source must be a SourceRecord."
            )

        object.__setattr__(
            self,
            "adapter_identifier",
            _require_string(
                self.adapter_identifier,
                "adapter_identifier",
            ),
        )

        object.__setattr__(
            self,
            "identifier",
            _require_string(
                self.identifier,
                "observation identifier",
            ),
        )

        object.__setattr__(
            self,
            "operation",
            _require_string(
                self.operation,
                "operation",
            ),
        )

        object.__setattr__(
            self,
            "retrieved_at",
            _validate_timestamp(
                self.retrieved_at,
            ),
        )

        object.__setattr__(
            self,
            "value",
            _freeze_value(
                self.value,
                "observation value",
            ),
        )

        object.__setattr__(
            self,
            "request",
            _freeze_value(
                self.request,
                "observation request",
            ),
        )

        object.__setattr__(
            self,
            "parents",
            _normalize_parents(
                self.parents,
            ),
        )

        object.__setattr__(
            self,
            "context",
            _optional_string(
                self.context,
                "observation context",
            ),
        )

        if self.descriptor is not None:
            if not isinstance(
                self.descriptor,
                SourceDescriptorRecord,
            ):
                raise ObservationError(
                    "descriptor must be a SourceDescriptorRecord "
                    "or None."
                )

            if self.descriptor.provider != self.source.provider:
                raise ObservationError(
                    "Source descriptor provider does not match "
                    "the source provider."
                )

    @classmethod
    def from_source_kernel(
        cls,
        source: object,
        observation: object,
        descriptor: object | None = None,
        adapter: object | None = None,
    ) -> "ObservationRecord":
        """
        Convert a SourceKernel observation into a bridge record.

        Structural validation always occurs.

        If an adapter is supplied, provenance is additionally
        validated against its declared identity and capabilities.

        No acquisition is performed by this method.
        """

        try:
            from source_kernel import (
                Observation,
                Source,
                SourceDescriptor,
                validate_observation,
            )
        except ImportError as error:
            raise SourceKernelIntegrationError(
                "SourceKernel is required for this operation."
            ) from error

        if not isinstance(source, Source):
            raise SourceKernelIntegrationError(
                "source must be a SourceKernel Source."
            )

        if not isinstance(observation, Observation):
            raise SourceKernelIntegrationError(
                "observation must be a SourceKernel Observation."
            )

        if descriptor is not None:
            if not isinstance(descriptor, SourceDescriptor):
                raise SourceKernelIntegrationError(
                    "descriptor must be a SourceKernel SourceDescriptor."
                )

        try:
            validation = validate_observation(
                observation,
                adapter=adapter,
            )
        except Exception as error:
            raise SourceKernelIntegrationError(
                "SourceKernel observation validation failed."
            ) from error

        if not validation.valid:
            messages = tuple(
                issue.message
                for issue in validation.issues
            )

            raise SourceKernelIntegrationError(
                "SourceKernel observation failed validation: "
                + "; ".join(messages)
            )

        provenance = observation.provenance

        if descriptor is not None:
            if descriptor.provider != source.provider:
                raise SourceKernelIntegrationError(
                    "Source descriptor provider does not match "
                    "the source provider."
                )

        try:
            source_record = SourceRecord.from_source_kernel(
                source
            )

            descriptor_record = (
                SourceDescriptorRecord.from_source_kernel(
                    descriptor
                )
                if descriptor is not None
                else None
            )

            return cls(
                source=source_record,
                adapter_identifier=provenance.source,
                identifier=observation.identifier,
                operation=provenance.operation.value,
                retrieved_at=provenance.retrieved_at,
                value=observation.value,
                request=provenance.request,
                parents=provenance.parents,
                context=provenance.context,
                descriptor=descriptor_record,
            )

        except ObservationError as error:
            raise SourceKernelIntegrationError(
                "SourceKernel observation could not be "
                "converted into an immutable bridge record."
            ) from error

    def to_dict(self) -> dict[str, Any]:
        """
        Return an independent JSON-compatible representation.

        The timestamp is normalized to UTC.
        Collection ordering is preserved.
        """

        return {
            "source": self.source.to_dict(),
            "adapter_identifier": self.adapter_identifier,
            "identifier": self.identifier,
            "operation": self.operation,
            "retrieved_at": _timestamp_to_string(
                self.retrieved_at
            ),
            "value": thaw_json(self.value),
            "request": thaw_json(self.request),
            "parents": list(self.parents),
            "context": self.context,
            "descriptor": (
                self.descriptor.to_dict()
                if self.descriptor is not None
                else None
            ),
        }

    @property
    def source_fingerprint(self) -> str:
        """Return the fingerprint of the associated source snapshot."""

        return self.source.fingerprint

    @property
    def fingerprint(self) -> str:
        """
        Return the deterministic fingerprint of the complete
        observation record, including its provenance.
        """

        return json_fingerprint(self.to_dict())

    def canonical_json(self) -> str:
        """Return deterministic JSON for the complete observation."""

        return canonical_json(self.to_dict())
