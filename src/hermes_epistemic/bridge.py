"""
Bridge orchestration for Hermes Epistemic.

The bridge coordinates runtime adapter lookup, explicit capability
mapping, prime-backed authorization, optional relational topology
guards, adapter execution, observation construction, and append-only
audit recording.

The bridge does not replace Hermes Agent's plugin lifecycle or
SourceKernel's observation contracts.

Important boundaries:

    - Adapter registration does not grant authorization.
    - Capability declarations do not establish trust.
    - Topology validation does not establish semantic validity.
    - Adapter responses are not SourceKernel observations.
    - Observation records preserve data and provenance; they do
      not establish the truth of acquired data.
    - An authorization decision does not bypass other guards.
    - Runtime execution is never attempted before authorization
      and its authorization event have been committed.
    - External runtime authorization never dispatches an adapter.
    - External runtime results are observations of actions already
      performed by that runtime.

The caller supplies timestamps and event identifiers. The bridge
does not read the system clock or generate random identifiers.

Python 3.11+
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .adapters import (
    AdapterError,
    AdapterExecutionError,
    AdapterRegistry,
    AdapterRequest,
    AdapterResponse,
    RuntimeAdapter,
    UnknownAdapterError,
    UndeclaredOperationError,
)
from .capabilities import (
    AuthorizationDecision,
    CapabilityError,
    CapabilityRegistry,
)
from .ledger import (
    Ledger,
    LedgerError,
    LedgerEvent,
)
from .observations import (
    ObservationRecord,
    SourceDescriptorRecord,
    SourceRecord,
)
from .primitives import (
    Identity,
    json_fingerprint,
    thaw_json,
)
from .topology_guard import (
    RelationalSnapshot,
    TopologyGuard,
    TopologyReport,
)


__all__ = [
    "BridgeError",
    "BridgeConfigurationError",
    "BridgeAuthorizationError",
    "BridgeTopologyError",
    "BridgeExecutionError",
    "BridgeAdapterContractError",
    "BridgeAuditError",
    "BridgeAuthorizationResult",
    "BridgeExecutionResult",
    "Bridge",
]


class BridgeError(RuntimeError):
    """Base exception for bridge orchestration failures."""


class BridgeConfigurationError(BridgeError):
    """Raised when bridge configuration or invocation is invalid."""


class BridgeAuthorizationError(BridgeError):
    """Raised when capability configuration cannot be resolved."""


class BridgeTopologyError(BridgeError):
    """Raised when topology validation cannot be completed."""


class BridgeExecutionError(BridgeError):
    """
    Raised when runtime execution fails.

    audit_event contains the committed failure event when failure
    recording succeeded. It is None when no failure event could
    be committed.
    """

    def __init__(
        self,
        message: str,
        *,
        audit_event: LedgerEvent | None = None,
    ) -> None:
        super().__init__(message)
        self.audit_event = audit_event


class BridgeAdapterContractError(BridgeExecutionError):
    """
    Raised when an adapter violates its declared execution contract.

    This is distinct from AdapterExecutionError, which represents
    an exception raised by the adapter implementation.
    """


class BridgeAuditError(BridgeError):
    """
    Raised when a required audit operation cannot be recorded.

    An audit failure after dispatch cannot retroactively prevent
    external side effects.
    """


@dataclass(frozen=True, slots=True)
class BridgeAuthorizationResult:
    """
    Immutable result of authorizing an externally dispatched tool.

    This result does not represent execution.

    The external runtime remains responsible for dispatching the
    tool after authorization succeeds.
    """

    authorization: AuthorizationDecision
    topology_report: TopologyReport
    ledger_event: LedgerEvent

    @property
    def allowed(self) -> bool:
        """Return whether authorization and topology validation passed."""
        return (
            self.authorization.allowed
            and self.topology_report.valid
        )

    @property
    def denied(self) -> bool:
        """Return whether the external tool invocation was denied."""
        return not self.allowed

    @property
    def event_id(self) -> str:
        """Return the committed authorization event identifier."""
        return self.ledger_event.event_id


@dataclass(frozen=True, slots=True)
class BridgeExecutionResult:
    """
    Immutable result of one bridge invocation.

    A denied invocation has no response or observation.

    An authorized invocation that fails during execution raises
    BridgeExecutionError. Its audit_event attribute identifies
    the committed failure event when one exists.

    ledger_events contains the events written by a completed or
    denied invocation.
    """

    authorization: AuthorizationDecision
    topology_report: TopologyReport
    response: AdapterResponse | None
    observation: ObservationRecord | None
    ledger_events: tuple[LedgerEvent, ...]

    @property
    def authorized(self) -> bool:
        """Return whether capability authorization succeeded."""
        return self.authorization.allowed

    @property
    def completed(self) -> bool:
        """Return whether execution produced a response and observation."""
        return (
            self.response is not None
            and self.observation is not None
        )

    @property
    def denied(self) -> bool:
        """Return whether the invocation was denied before dispatch."""
        return (
            not self.authorization.allowed
            or not self.topology_report.valid
        )


class Bridge:
    """
    Coordinate authorization, validation, execution, and audit.

    Parameters
    ----------
    adapters:
        Registry of runtime adapters.

    capabilities:
        Trusted, immutable capability configuration.

    ledger:
        Append-only audit ledger.

    capability_identities:
        Explicit mapping from adapter-declared capability names
        to CapabilityDefinition identities.

    tool_identities:
        Explicit mapping from (adapter identifier, operation name)
        pairs to the tool identities used by CapabilityRegistry.

    topology_snapshot:
        Optional relational structure used for context membership
        validation.

    context_nodes:
        Nodes that must exist in topology_snapshot when a snapshot
        is configured.

    The bridge does not modify adapter or capability configuration.
    The supplied ledger remains appendable.
    """

    def __init__(
        self,
        *,
        adapters: AdapterRegistry,
        capabilities: CapabilityRegistry,
        ledger: Ledger,
        capability_identities: Mapping[str, Identity],
        tool_identities: Mapping[tuple[str, str], Identity],
        topology_snapshot: RelationalSnapshot | None = None,
        context_nodes: tuple[str, ...] = (),
    ) -> None:

        if not isinstance(adapters, AdapterRegistry):
            raise BridgeConfigurationError(
                "adapters must be an AdapterRegistry."
            )

        if not isinstance(capabilities, CapabilityRegistry):
            raise BridgeConfigurationError(
                "capabilities must be a CapabilityRegistry."
            )

        if not isinstance(ledger, Ledger):
            raise BridgeConfigurationError(
                "ledger must be a Ledger."
            )

        if not isinstance(capability_identities, Mapping):
            raise BridgeConfigurationError(
                "capability_identities must be a mapping."
            )

        if not isinstance(tool_identities, Mapping):
            raise BridgeConfigurationError(
                "tool_identities must be a mapping."
            )

        normalized_capabilities: dict[str, Identity] = {}

        for name, identity in capability_identities.items():

            if (
                not isinstance(name, str)
                or not name
                or name != name.strip()
            ):
                raise BridgeConfigurationError(
                    "Capability mapping names must be non-empty "
                    "strings without surrounding whitespace."
                )

            if not isinstance(identity, Identity):
                raise BridgeConfigurationError(
                    "Capability mapping values must be Identity instances."
                )

            if capabilities.definition_for_identity(identity) is None:
                raise BridgeConfigurationError(
                    "Capability mapping references an undeclared "
                    f"capability identity: {identity!r}."
                )

            normalized_capabilities[name] = identity

        normalized_tools: dict[tuple[str, str], Identity] = {}

        for key, identity in tool_identities.items():

            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or any(
                    not isinstance(part, str)
                    or not part
                    or part != part.strip()
                    for part in key
                )
            ):
                raise BridgeConfigurationError(
                    "Tool mapping keys must be "
                    "(adapter_identifier, operation_name) tuples."
                )

            if not isinstance(identity, Identity):
                raise BridgeConfigurationError(
                    "Tool mapping values must be Identity instances."
                )

            normalized_tools[key] = identity

        if topology_snapshot is not None:

            if not isinstance(topology_snapshot, RelationalSnapshot):
                raise BridgeConfigurationError(
                    "topology_snapshot must be a RelationalSnapshot."
                )

            if not isinstance(context_nodes, tuple):
                raise BridgeConfigurationError(
                    "context_nodes must be an immutable tuple."
                )

            if any(
                not isinstance(node, str) or not node.strip()
                for node in context_nodes
            ):
                raise BridgeConfigurationError(
                    "Every context node must be a non-empty string."
                )

            try:
                initial_report = TopologyGuard.validate_context(
                    topology_snapshot,
                    context_nodes,
                )
            except Exception as error:
                raise BridgeConfigurationError(
                    "Unable to validate the configured topology context."
                ) from error

            if not initial_report.valid:
                raise BridgeConfigurationError(
                    "Configured context contains unknown topology nodes."
                )

        elif context_nodes:
            raise BridgeConfigurationError(
                "context_nodes cannot be configured without "
                "a topology_snapshot."
            )

        self._adapters = adapters
        self._capabilities = capabilities
        self._ledger = ledger
        self._capability_identities = normalized_capabilities
        self._tool_identities = normalized_tools
        self._topology_snapshot = topology_snapshot
        self._context_nodes = context_nodes

    @property
    def adapters(self) -> AdapterRegistry:
        """Return the configured runtime adapter registry."""
        return self._adapters

    @property
    def capabilities(self) -> CapabilityRegistry:
        """Return the configured capability registry."""
        return self._capabilities

    @property
    def ledger(self) -> Ledger:
        """Return the configured append-only ledger."""
        return self._ledger

    def _resolve_tool_identity(
        self,
        adapter_identifier: str,
        operation_name: str,
    ) -> Identity:
        """Resolve the explicitly configured tool identity."""

        key = (adapter_identifier, operation_name)
        identity = self._tool_identities.get(key)

        if identity is None:
            raise BridgeAuthorizationError(
                "No tool identity is configured for "
                f"adapter operation {key!r}."
            )

        return identity

    def _validate_operation_capabilities(
        self,
        adapter: RuntimeAdapter,
        operation_name: str,
        tool_identity: Identity,
    ) -> None:
        """
        Verify that adapter and trusted capability declarations agree.

        If the tool has no registered requirement, this method
        leaves the decision to CapabilityRegistry.authorize().
        That allows its explicit UNKNOWN_TOOL decision to be
        recorded by the bridge.

        When a requirement exists, the adapter's declared capability
        names must resolve to exactly the required prime identifiers.
        """

        descriptor = adapter.descriptor
        operation = descriptor.get_operation(operation_name)

        resolved_primes: list[int] = []

        for capability_name in operation.required_capabilities:

            identity = self._capability_identities.get(
                capability_name
            )

            if identity is None:
                raise BridgeAuthorizationError(
                    "Adapter operation references an unmapped "
                    f"capability name: {capability_name!r}."
                )

            definition = self._capabilities.definition_for_identity(
                identity
            )

            if definition is None:
                raise BridgeAuthorizationError(
                    "Mapped capability identity is not declared "
                    f"in the capability registry: {identity!r}."
                )

            resolved_primes.append(definition.prime)

        resolved = tuple(sorted(resolved_primes))

        if len(resolved) != len(set(resolved)):
            raise BridgeAuthorizationError(
                "Adapter operation resolves to duplicate capability primes."
            )

        requirement = self._capabilities.requirement_for(
            tool_identity
        )

        if requirement is None:
            return

        if resolved != requirement.required_primes:
            raise BridgeAuthorizationError(
                "Adapter capability declarations do not match "
                "the trusted tool capability requirements."
            )

    def _validate_topology(self) -> TopologyReport:
        """Validate configured context membership, if applicable."""

        if self._topology_snapshot is None:
            return TopologyReport.success()

        try:
            return TopologyGuard.validate_context(
                self._topology_snapshot,
                self._context_nodes,
            )
        except Exception as error:
            raise BridgeTopologyError(
                "Topology validation could not be completed."
            ) from error

    def _append_event(
        self,
        *,
        event_id: str,
        timestamp: datetime,
        operation: str,
        input_fingerprint: str | None,
        output_fingerprint: str | None,
        evidence_refs: tuple[str, ...] = (),
        provenance_refs: tuple[str, ...] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> LedgerEvent:
        """Append one event and convert ledger failures into bridge errors."""

        try:
            return self._ledger.append(
                event_id=event_id,
                timestamp=timestamp,
                operation=operation,
                input_fingerprint=input_fingerprint,
                output_fingerprint=output_fingerprint,
                evidence_refs=evidence_refs,
                provenance_refs=provenance_refs,
                metadata=metadata,
            )
        except LedgerError as error:
            raise BridgeAuditError(
                f"Unable to append audit event {event_id!r}."
            ) from error

    def _ensure_event_ids_available(
        self,
        event_ids: tuple[str, ...],
    ) -> None:
        """
        Reject already-used event identifiers before dispatch.

        The ledger remains the final authority on uniqueness because
        another writer could append between this check and the
        authorization append.
        """

        try:
            duplicates = tuple(
                event_id
                for event_id in event_ids
                if self._ledger.contains(event_id)
            )
        except LedgerError as error:
            raise BridgeAuditError(
                "Unable to verify audit event identifier availability."
            ) from error

        if duplicates:
            raise BridgeAuditError(
                "Audit event identifiers have already been used: "
                f"{duplicates!r}."
            )

    @staticmethod
    def _identity_metadata(identity: Identity) -> dict[str, str]:
        """Return the stable serialized representation of an identity."""
        return {
            "namespace": identity.namespace,
            "identifier": identity.identifier,
        }

    @staticmethod
    def _topology_metadata(
        report: TopologyReport,
    ) -> dict[str, Any]:
        """Serialize a topology report for ledger metadata."""

        return {
            "valid": report.valid,
            "issues": [
                {
                    "code": (
                        issue.code.value
                        if hasattr(issue.code, "value")
                        else str(issue.code)
                    ),
                    "message": issue.message,
                    "nodes": list(issue.nodes),
                }
                for issue in report.issues
            ],
        }

    def authorize_tool(
        self,
        *,
        agent: Identity,
        tool_identity: Identity,
        event_id: str,
        timestamp: datetime,
        input_fingerprint: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> BridgeAuthorizationResult:
        """
        Authorize a tool dispatched by an external runtime.

        This method never executes an adapter or performs an external
        action. It is intended for pre-dispatch authorization hooks.

        The caller supplies the trusted agent identity, registered
        tool identity, event identifier, timestamp, and input
        fingerprint.

        Both capability authorization and topology validation must
        succeed before the result is allowed.

        The authorization or denial event is committed before the
        method returns.
        """

        if not isinstance(agent, Identity):
            raise BridgeConfigurationError(
                "agent must be an Identity."
            )

        if not isinstance(tool_identity, Identity):
            raise BridgeConfigurationError(
                "tool_identity must be an Identity."
            )

        if (
            not isinstance(event_id, str)
            or not event_id
            or event_id != event_id.strip()
        ):
            raise BridgeConfigurationError(
                "event_id must be a non-empty stable string."
            )

        if not isinstance(timestamp, datetime):
            raise BridgeConfigurationError(
                "timestamp must be a datetime."
            )

        if (
            not isinstance(input_fingerprint, str)
            or not input_fingerprint
            or input_fingerprint != input_fingerprint.strip()
        ):
            raise BridgeConfigurationError(
                "input_fingerprint must be a non-empty string."
            )

        if metadata is not None and not isinstance(metadata, Mapping):
            raise BridgeConfigurationError(
                "metadata must be a mapping or None."
            )

        try:
            authorization = self._capabilities.authorize(
                agent,
                tool_identity,
            )
        except CapabilityError as error:
            raise BridgeAuthorizationError(
                "Capability authorization could not be evaluated."
            ) from error

        topology_report = self._validate_topology()

        allowed = (
            authorization.allowed
            and topology_report.valid
        )

        operation = (
            "hermes.tool.authorized"
            if allowed
            else "hermes.tool.denied"
        )

        suffix = ".authorized" if allowed else ".denied"
        authorization_event_id = f"{event_id}{suffix}"

        self._ensure_event_ids_available(
            (authorization_event_id,)
        )

        event_metadata: dict[str, Any] = {
            "agent": self._identity_metadata(agent),
            "tool_identity": self._identity_metadata(tool_identity),
            "authorization": {
                "allowed": authorization.allowed,
                "reason": authorization.reason.value,
                "required_primes": list(
                    authorization.required_primes
                ),
                "assigned_primes": list(
                    authorization.assigned_primes
                ),
                "missing_primes": list(
                    authorization.missing_primes
                ),
            },
            "topology": self._topology_metadata(topology_report),
        }

        if metadata is not None:
            event_metadata["invocation"] = dict(metadata)

        event = self._append_event(
            event_id=authorization_event_id,
            timestamp=timestamp,
            operation=operation,
            input_fingerprint=input_fingerprint,
            output_fingerprint=None,
            metadata=event_metadata,
        )

        return BridgeAuthorizationResult(
            authorization=authorization,
            topology_report=topology_report,
            ledger_event=event,
        )

    def record_external_result(
        self,
        *,
        authorization_event: LedgerEvent,
        event_id: str,
        timestamp: datetime,
        tool_name: str,
        status: str,
        output_fingerprint: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LedgerEvent:
        """
        Record the outcome of an externally dispatched tool.

        This is an observation of an action already performed by
        the external runtime. It cannot retroactively authorize,
        prevent, or reverse that action.

        The authorization event must be a successful Hermes
        authorization event already committed to this ledger.
        """

        if not isinstance(authorization_event, LedgerEvent):
            raise BridgeConfigurationError(
                "authorization_event must be a LedgerEvent."
            )

        try:
            stored_event = self._ledger.get(
                authorization_event.event_id
            )
        except LedgerError as error:
            raise BridgeAuditError(
                "Unable to retrieve the referenced authorization event."
            ) from error

        if stored_event is None or stored_event != authorization_event:
            raise BridgeAuditError(
                "The referenced authorization event is not the "
                "matching event stored in this ledger."
            )

        if stored_event.operation != "hermes.tool.authorized":
            raise BridgeAuditError(
                "External results require a successful Hermes "
                "authorization event."
            )

        if (
            not isinstance(event_id, str)
            or not event_id
            or event_id != event_id.strip()
        ):
            raise BridgeConfigurationError(
                "event_id must be a non-empty stable string."
            )

        if not isinstance(timestamp, datetime):
            raise BridgeConfigurationError(
                "timestamp must be a datetime."
            )

        if (
            not isinstance(tool_name, str)
            or not tool_name
            or tool_name != tool_name.strip()
        ):
            raise BridgeConfigurationError(
                "tool_name must be a non-empty string."
            )

        if status not in {
            "success",
            "error",
            "blocked",
            "cancelled",
        }:
            raise BridgeConfigurationError(
                "Unsupported external tool status."
            )

        if output_fingerprint is not None:
            if (
                not isinstance(output_fingerprint, str)
                or not output_fingerprint
                or output_fingerprint != output_fingerprint.strip()
            ):
                raise BridgeConfigurationError(
                    "output_fingerprint must be a non-empty string or None."
                )

        if metadata is not None and not isinstance(metadata, Mapping):
            raise BridgeConfigurationError(
                "metadata must be a mapping or None."
            )

        self._ensure_event_ids_available((event_id,))

        event_metadata: dict[str, Any] = {
            "tool_name": tool_name,
            "status": status,
            "authorization_event_id": stored_event.event_id,
        }

        if metadata is not None:
            event_metadata["result"] = dict(metadata)

        return self._append_event(
            event_id=event_id,
            timestamp=timestamp,
            operation="hermes.tool.result",
            input_fingerprint=stored_event.input_fingerprint,
            output_fingerprint=output_fingerprint,
            provenance_refs=(stored_event.event_id,),
            metadata=event_metadata,
        )

    def _record_denial(
        self,
        *,
        event_id: str,
        timestamp: datetime,
        request: AdapterRequest,
        agent: Identity,
        authorization: AuthorizationDecision,
        topology_report: TopologyReport,
    ) -> LedgerEvent:
        """Record a denied invocation without dispatching the adapter."""

        input_fingerprint = json_fingerprint(request.to_dict())

        metadata = {
            "agent": self._identity_metadata(agent),
            "adapter_id": request.adapter_id,
            "operation": request.operation,
            "authorization": {
                "allowed": authorization.allowed,
                "reason": authorization.reason.value,
                "required_primes": list(
                    authorization.required_primes
                ),
                "assigned_primes": list(
                    authorization.assigned_primes
                ),
                "missing_primes": list(
                    authorization.missing_primes
                ),
            },
            "topology": self._topology_metadata(topology_report),
        }

        return self._append_event(
            event_id=event_id,
            timestamp=timestamp,
            operation="adapter.dispatch.denied",
            input_fingerprint=input_fingerprint,
            output_fingerprint=None,
            metadata=metadata,
        )

    def _record_failure(
        self,
        *,
        event_id: str,
        timestamp: datetime,
        input_fingerprint: str,
        authorization_event: LedgerEvent,
        agent: Identity,
        request: AdapterRequest,
        error: Exception,
    ) -> LedgerEvent:
        """Record a failed adapter invocation."""

        return self._append_event(
            event_id=event_id,
            timestamp=timestamp,
            operation="adapter.dispatch.failed",
            input_fingerprint=input_fingerprint,
            output_fingerprint=None,
            provenance_refs=(authorization_event.event_id,),
            metadata={
                "agent": self._identity_metadata(agent),
                "adapter_id": request.adapter_id,
                "operation": request.operation,
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
        )

    def _create_observation(
        self,
        *,
        adapter: RuntimeAdapter,
        request: AdapterRequest,
        response: AdapterResponse,
        identifier: str,
        timestamp: datetime,
        context: str | None,
    ) -> ObservationRecord:
        """
        Construct a bridge-owned observation from an adapter response.

        This is intentionally not a SourceKernel Observation.
        """

        descriptor = adapter.descriptor

        source = SourceRecord(
            source_id=f"adapter:{descriptor.identifier}",
            provider=descriptor.runtime,
            name=descriptor.identifier,
            description=descriptor.description or None,
            metadata={
                "adapter_version": descriptor.version,
                "adapter_schema_version": descriptor.schema_version,
            },
        )

        source_descriptor = SourceDescriptorRecord(
            provider=descriptor.runtime,
            description=descriptor.description or None,
            version=descriptor.version,
        )

        return ObservationRecord(
            source=source,
            adapter_identifier=descriptor.identifier,
            identifier=identifier,
            operation=request.operation,
            retrieved_at=timestamp,
            value=thaw_json(response.payload),
            request=thaw_json(request.payload),
            parents=(),
            context=context,
            descriptor=source_descriptor,
        )

    def execute(
        self,
        *,
        agent: Identity,
        request: AdapterRequest,
        event_id: str,
        timestamp: datetime,
        context: str | None = None,
    ) -> BridgeExecutionResult:
        """
        Execute one authorized adapter operation.

        The sequence is:

            1. Validate invocation arguments.
            2. Resolve the adapter and declared operation.
            3. Resolve explicit tool and capability identities.
            4. Verify declarations when a trusted requirement exists.
            5. Evaluate capability authorization.
            6. Evaluate topology guards.
            7. Record a denial and return without dispatch, if denied.
            8. Verify audit event identifiers and record authorization.
            9. Execute the runtime adapter.
           10. Validate the response envelope.
           11. Construct an immutable observation.
           12. Append the completion event.

        The caller supplies event_id and timestamp.

        A successful authorization event is committed before the
        adapter is invoked. A failure to append the completion event
        after execution cannot retroactively prevent external side
        effects; it is surfaced as BridgeAuditError.
        """

        if not isinstance(agent, Identity):
            raise BridgeConfigurationError(
                "agent must be an Identity."
            )

        if not isinstance(request, AdapterRequest):
            raise BridgeConfigurationError(
                "request must be an AdapterRequest."
            )

        if (
            not isinstance(event_id, str)
            or not event_id
            or event_id != event_id.strip()
        ):
            raise BridgeConfigurationError(
                "event_id must be a non-empty string "
                "without surrounding whitespace."
            )

        if not isinstance(timestamp, datetime):
            raise BridgeConfigurationError(
                "timestamp must be a datetime."
            )

        if context is not None:
            if (
                not isinstance(context, str)
                or not context
                or context != context.strip()
            ):
                raise BridgeConfigurationError(
                    "context must be a non-empty string or None."
                )

        try:
            adapter = self._adapters.get(request.adapter_id)
        except UnknownAdapterError:
            raise
        except AdapterError:
            raise

        if not isinstance(adapter, RuntimeAdapter):
            raise BridgeConfigurationError(
                "Adapter registry returned an invalid runtime adapter."
            )

        if not adapter.supports(request.operation):
            raise UndeclaredOperationError(
                f"Adapter {request.adapter_id!r} does not declare "
                f"operation {request.operation!r}."
            )

        tool_identity = self._resolve_tool_identity(
            request.adapter_id,
            request.operation,
        )

        self._validate_operation_capabilities(
            adapter,
            request.operation,
            tool_identity,
        )

        try:
            authorization = self._capabilities.authorize(
                agent,
                tool_identity,
            )
        except CapabilityError as error:
            raise BridgeAuthorizationError(
                "Capability authorization could not be evaluated."
            ) from error

        topology_report = self._validate_topology()

        if not authorization.allowed or not topology_report.valid:

            denial_event = self._record_denial(
                event_id=f"{event_id}.denied",
                timestamp=timestamp,
                request=request,
                agent=agent,
                authorization=authorization,
                topology_report=topology_report,
            )

            return BridgeExecutionResult(
                authorization=authorization,
                topology_report=topology_report,
                response=None,
                observation=None,
                ledger_events=(denial_event,),
            )

        authorization_event_id = f"{event_id}.authorized"
        failure_event_id = f"{event_id}.failed"
        completion_event_id = f"{event_id}.completed"

        self._ensure_event_ids_available(
            (
                authorization_event_id,
                failure_event_id,
                completion_event_id,
            )
        )

        input_fingerprint = json_fingerprint(request.to_dict())

        authorization_event = self._append_event(
            event_id=authorization_event_id,
            timestamp=timestamp,
            operation="adapter.dispatch.authorized",
            input_fingerprint=input_fingerprint,
            output_fingerprint=None,
            metadata={
                "agent": self._identity_metadata(agent),
                "adapter_id": request.adapter_id,
                "operation": request.operation,
                "tool_identity": self._identity_metadata(tool_identity),
                "authorization_reason": authorization.reason.value,
                "required_primes": list(
                    authorization.required_primes
                ),
                "assigned_primes": list(
                    authorization.assigned_primes
                ),
            },
        )

        try:
            response = adapter.execute(request)

        except Exception as error:

            failure_event = self._record_failure(
                event_id=failure_event_id,
                timestamp=timestamp,
                input_fingerprint=input_fingerprint,
                authorization_event=authorization_event,
                agent=agent,
                request=request,
                error=error,
            )

            if isinstance(error, AdapterError):
                raise BridgeAdapterContractError(
                    "Runtime adapter violated its execution contract.",
                    audit_event=failure_event,
                ) from error

            if isinstance(error, AdapterExecutionError):
                raise BridgeExecutionError(
                    "Runtime adapter execution failed.",
                    audit_event=failure_event,
                ) from error

            raise BridgeExecutionError(
                "Runtime adapter execution failed unexpectedly.",
                audit_event=failure_event,
            ) from error

        if not isinstance(response, AdapterResponse):

            contract_error = BridgeAdapterContractError(
                "Runtime adapter returned an invalid response type."
            )

            failure_event = self._record_failure(
                event_id=failure_event_id,
                timestamp=timestamp,
                input_fingerprint=input_fingerprint,
                authorization_event=authorization_event,
                agent=agent,
                request=request,
                error=contract_error,
            )

            raise BridgeAdapterContractError(
                "Runtime adapter returned an invalid response type.",
                audit_event=failure_event,
            ) from contract_error

        if (
            response.adapter_id != request.adapter_id
            or response.operation != request.operation
        ):

            contract_error = BridgeAdapterContractError(
                "Runtime adapter response identity does not match "
                "the original request."
            )

            failure_event = self._record_failure(
                event_id=failure_event_id,
                timestamp=timestamp,
                input_fingerprint=input_fingerprint,
                authorization_event=authorization_event,
                agent=agent,
                request=request,
                error=contract_error,
            )

            raise BridgeAdapterContractError(
                "Runtime adapter response identity does not match "
                "the original request.",
                audit_event=failure_event,
            ) from contract_error

        observation = self._create_observation(
            adapter=adapter,
            request=request,
            response=response,
            identifier=f"{event_id}.observation",
            timestamp=timestamp,
            context=context,
        )

        output_fingerprint = json_fingerprint(response.to_dict())

        completion_event = self._append_event(
            event_id=completion_event_id,
            timestamp=timestamp,
            operation="adapter.dispatch.completed",
            input_fingerprint=input_fingerprint,
            output_fingerprint=output_fingerprint,
            evidence_refs=(observation.identifier,),
            provenance_refs=(authorization_event.event_id,),
            metadata={
                "agent": self._identity_metadata(agent),
                "adapter_id": request.adapter_id,
                "operation": request.operation,
                "observation_fingerprint": observation.fingerprint,
                "source_fingerprint": observation.source_fingerprint,
            },
        )

        return BridgeExecutionResult(
            authorization=authorization,
            topology_report=topology_report,
            response=response,
            observation=observation,
            ledger_events=(
                authorization_event,
                completion_event,
            ),
        )