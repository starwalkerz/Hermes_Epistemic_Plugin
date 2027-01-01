"""
Hermes Agent SDK integration for Hermes Epistemic.

Hermes owns tool registration, dispatch, execution, and lifecycle.
This plugin authorizes proposed tool calls before dispatch and records
the results reported by Hermes after dispatch. It never executes a
Hermes tool or invokes a runtime adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import logging
import math
from threading import RLock
from typing import Any

from hermes_sdk import HookContext, Plugin, SetupContext, tool
from hermes_sdk.hooks import ToolBlock

from .adapters import AdapterRegistry
from .bridge import Bridge
from .capabilities import (
    AgentCapabilityAssignment,
    CapabilityDefinition,
    CapabilityRegistry,
    ToolCapabilityRequirement,
)
from .ledger import Ledger
from .primitives import Identity, json_fingerprint


__all__ = [
    "PLUGIN_NAME",
    "PLUGIN_VERSION",
    "PluginConfigurationError",
    "PluginStateError",
    "plugin",
]


PLUGIN_NAME = "hermes-epistemic"
PLUGIN_VERSION = "0.1.0"

_STATE_KEY = "hermes_epistemic"
_STATE_SCHEMA_VERSION = 1

_BLOCK_MESSAGE = (
    "Hermes Epistemic denied this tool invocation because "
    "authorization could not be established."
)

# Hook callbacks may run concurrently in one plugin process. The state
# envelope contains both the ledger and pending call correlations, so
# serialize each restore/modify/persist transaction.
_STATE_LOCK = RLock()
_LOGGER = logging.getLogger(__name__)

plugin = Plugin()


class PluginConfigurationError(RuntimeError):
    """Raised when plugin configuration is missing or invalid."""


class PluginStateError(RuntimeError):
    """Raised when plugin state cannot be restored or persisted."""


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PluginConfigurationError(f"{name} must be a mapping.")
    return value


def _require_string(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
    ):
        raise PluginConfigurationError(
            f"{name} must be a non-empty string without surrounding whitespace."
        )
    return value


def _identity_from_config(value: Any, name: str) -> Identity:
    mapping = _require_mapping(value, name)
    namespace = _require_string(
        mapping.get("namespace"),
        f"{name}.namespace",
    )
    identifier = _require_string(
        mapping.get("identifier"),
        f"{name}.identifier",
    )
    try:
        return Identity(namespace=namespace, identifier=identifier)
    except Exception as error:
        raise PluginConfigurationError(
            f"{name} is not a valid identity."
        ) from error


def _configuration_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise PluginConfigurationError(
            f"{name} must be a list or tuple."
        )
    return list(value)


def _configuration_integer_list(
    value: Any,
    name: str,
) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise PluginConfigurationError(
            f"{name} must be a list or tuple of integers."
        )

    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise PluginConfigurationError(
                f"{name} must contain only integers."
            )
        result.append(item)

    return tuple(result)


def _load_configuration(settings: Any) -> dict[str, Any]:
    keys = (
        "agent_identity",
        "capability_definitions",
        "capability_assignments",
        "tool_requirements",
        "capability_identities",
        "tool_identities",
    )

    config: dict[str, Any] = {}
    for key in keys:
        try:
            value = settings.get(key, None)
        except Exception as error:
            raise PluginConfigurationError(
                f"Unable to read plugin setting {key!r}."
            ) from error

        if value is not None:
            config[key] = value

    return config


def _build_capability_registry(
    config: Mapping[str, Any],
) -> CapabilityRegistry:
    definitions_config = _configuration_list(
        config.get("capability_definitions", []),
        "capability_definitions",
    )
    assignments_config = _configuration_list(
        config.get("capability_assignments", []),
        "capability_assignments",
    )
    requirements_config = _configuration_list(
        config.get("tool_requirements", []),
        "tool_requirements",
    )

    definitions: list[CapabilityDefinition] = []
    for index, item in enumerate(definitions_config):
        entry = _require_mapping(
            item,
            f"capability_definitions[{index}]",
        )
        identity = _identity_from_config(
            entry.get("identity"),
            f"capability_definitions[{index}].identity",
        )
        prime = entry.get("prime")
        if isinstance(prime, bool) or not isinstance(prime, int):
            raise PluginConfigurationError(
                f"capability_definitions[{index}].prime must be an integer."
            )

        try:
            definitions.append(
                CapabilityDefinition(identity=identity, prime=prime)
            )
        except Exception as error:
            raise PluginConfigurationError(
                f"Invalid capability definition at index {index}."
            ) from error

    assignments: list[AgentCapabilityAssignment] = []
    for index, item in enumerate(assignments_config):
        entry = _require_mapping(
            item,
            f"capability_assignments[{index}]",
        )
        assignment_id = _identity_from_config(
            entry.get("assignment_id"),
            f"capability_assignments[{index}].assignment_id",
        )
        agent = _identity_from_config(
            entry.get("agent"),
            f"capability_assignments[{index}].agent",
        )
        issued_by = _identity_from_config(
            entry.get("issued_by"),
            f"capability_assignments[{index}].issued_by",
        )
        primes = _configuration_integer_list(
            entry.get("primes"),
            f"capability_assignments[{index}].primes",
        )

        try:
            assignments.append(
                AgentCapabilityAssignment(
                    assignment_id=assignment_id,
                    agent=agent,
                    issued_by=issued_by,
                    primes=primes,
                )
            )
        except Exception as error:
            raise PluginConfigurationError(
                f"Invalid capability assignment at index {index}."
            ) from error

    requirements: list[ToolCapabilityRequirement] = []
    for index, item in enumerate(requirements_config):
        entry = _require_mapping(
            item,
            f"tool_requirements[{index}]",
        )
        tool_identity = _identity_from_config(
            entry.get("tool"),
            f"tool_requirements[{index}].tool",
        )
        required_primes = _configuration_integer_list(
            entry.get("required_primes"),
            f"tool_requirements[{index}].required_primes",
        )

        try:
            requirements.append(
                ToolCapabilityRequirement(
                    tool=tool_identity,
                    required_primes=required_primes,
                )
            )
        except Exception as error:
            raise PluginConfigurationError(
                f"Invalid tool requirement at index {index}."
            ) from error

    try:
        return CapabilityRegistry(
            definitions=tuple(definitions),
            assignments=tuple(assignments),
            requirements=tuple(requirements),
        )
    except Exception as error:
        raise PluginConfigurationError(
            "Unable to construct the capability registry."
        ) from error


def _build_capability_identity_mapping(
    config: Mapping[str, Any],
) -> dict[str, Identity]:
    raw = _require_mapping(
        config.get("capability_identities", {}),
        "capability_identities",
    )

    result: dict[str, Identity] = {}
    for name, value in raw.items():
        capability_name = _require_string(
            name,
            "capability_identities key",
        )
        result[capability_name] = _identity_from_config(
            value,
            f"capability_identities[{capability_name!r}]",
        )

    return result


def _build_host_tool_identities(
    config: Mapping[str, Any],
) -> dict[str, Identity]:
    raw = _require_mapping(
        config.get("tool_identities", {}),
        "tool_identities",
    )

    result: dict[str, Identity] = {}
    for tool_name, value in raw.items():
        name = _require_string(
            tool_name,
            "tool_identities key",
        )
        result[name] = _identity_from_config(
            value,
            f"tool_identities[{name!r}]",
        )

    if not result:
        raise PluginConfigurationError(
            "tool_identities must explicitly bind at least one Hermes tool."
        )

    return result


def _build_bridge(
    config: Mapping[str, Any],
    ledger: Ledger,
) -> tuple[Bridge, Identity, dict[str, Identity]]:
    agent = _identity_from_config(
        config.get("agent_identity"),
        "agent_identity",
    )
    capabilities = _build_capability_registry(config)
    capability_identities = _build_capability_identity_mapping(config)
    host_tool_identities = _build_host_tool_identities(config)

    bridge = Bridge(
        adapters=AdapterRegistry(),
        capabilities=capabilities,
        ledger=ledger,
        capability_identities=capability_identities,
        # Hermes dispatches its own tools. The adapter-operation mapping
        # is intentionally empty on this external authorization path.
        tool_identities={},
    )

    return bridge, agent, host_tool_identities


def _restore_state(
    state_service: Any,
) -> tuple[Ledger, dict[str, str]]:
    try:
        stored = state_service.get(_STATE_KEY, None)
    except Exception as error:
        raise PluginStateError(
            "Unable to read Hermes Epistemic plugin state."
        ) from error

    if stored is None:
        return Ledger(), {}

    if not isinstance(stored, Mapping):
        raise PluginStateError(
            "Stored Hermes Epistemic state must be a mapping."
        )

    if stored.get("schema_version") != _STATE_SCHEMA_VERSION:
        raise PluginStateError(
            "Unsupported Hermes Epistemic plugin state schema."
        )

    ledger_data = stored.get("ledger")
    pending_data = stored.get("pending_authorizations", {})

    if not isinstance(ledger_data, Mapping):
        raise PluginStateError(
            "Stored Hermes Epistemic ledger must be a mapping."
        )

    if not isinstance(pending_data, Mapping):
        raise PluginStateError(
            "Stored pending authorizations must be a mapping."
        )

    try:
        ledger = Ledger.from_mapping(ledger_data)
    except Exception as error:
        raise PluginStateError(
            "Unable to restore the Hermes Epistemic audit ledger."
        ) from error

    pending: dict[str, str] = {}
    for call_id, event_id in pending_data.items():
        if (
            not isinstance(call_id, str)
            or not call_id
            or not isinstance(event_id, str)
            or not event_id
        ):
            raise PluginStateError(
                "Stored authorization correlations are invalid."
            )

        event = ledger.get(event_id)
        if event is None:
            raise PluginStateError(
                "A pending authorization references a missing ledger event."
            )

        if event.operation != "hermes.tool.authorized":
            raise PluginStateError(
                "A pending authorization references an event "
                "that is not a successful external authorization."
            )

        pending[call_id] = event_id

    return ledger, pending


def _persist_state(
    state_service: Any,
    ledger: Ledger,
    pending_authorizations: Mapping[str, str],
) -> None:
    envelope = {
        "schema_version": _STATE_SCHEMA_VERSION,
        "ledger": ledger.to_dict(),
        "pending_authorizations": dict(pending_authorizations),
    }

    try:
        state_service.set(_STATE_KEY, envelope)
    except Exception as error:
        raise PluginStateError(
            "Unable to persist Hermes Epistemic plugin state."
        ) from error


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_host_metadata(
    values: Mapping[str, Any],
) -> dict[str, Any]:
    """Retain only finite JSON-compatible scalar host metadata."""
    result: dict[str, Any] = {}

    for key, value in values.items():
        if value is None or isinstance(value, (str, bool, int)):
            result[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            result[key] = value

    return result


def _normalize_status(
    status: Any,
    error_type: Any,
    error_message: Any,
) -> str:
    if error_type is not None or error_message is not None:
        return "error"

    if status is None:
        return "success"

    if isinstance(status, str):
        normalized = status.strip().lower()
        if normalized in {"success", "error", "blocked", "cancelled"}:
            return normalized
        if normalized in {"failed", "failure"}:
            return "error"
        if normalized in {"canceled", "cancel"}:
            return "cancelled"

    return "error"


def _validate_activation(services: Any) -> None:
    config = _load_configuration(services.settings)
    ledger, _pending = _restore_state(services.state)
    _build_bridge(config, ledger)


@plugin.setup
def setup(context: SetupContext) -> None:
    """Validate configuration and persisted state at profile activation."""
    _validate_activation(context.services)
    return None


@plugin.on(tool.before_call)
def authorize_tool_call(
    context: HookContext,
    event: Any,
) -> ToolBlock | None:
    """Authorize a proposed Hermes tool call before host dispatch."""
    with _STATE_LOCK:
        try:
            services = context.services
            config = _load_configuration(services.settings)
            ledger, pending = _restore_state(services.state)
            bridge, agent, host_tool_identities = _build_bridge(
                config,
                ledger,
            )

            tool_name = _require_string(event.tool_name, "tool_name")
            call_id = _require_string(
                getattr(event, "tool_call_id", None),
                "tool_call_id",
            )

            if call_id in pending:
                raise PluginStateError(
                    "The host reused a tool-call identifier that is still pending."
                )

            if ledger.contains(f"{call_id}.authorized") or ledger.contains(
                f"{call_id}.denied"
            ):
                raise PluginStateError(
                    "The host reused a tool-call identifier already recorded in the ledger."
                )

            tool_identity = host_tool_identities.get(tool_name)
            if tool_identity is None:
                raise PluginConfigurationError(
                    f"No explicit tool identity is configured for {tool_name!r}."
                )

            if not isinstance(event.args, Mapping):
                raise PluginConfigurationError(
                    "Hermes tool arguments must be a mapping."
                )

            metadata = _safe_host_metadata({
                "host_tool_name": tool_name,
                "task_id": getattr(event, "task_id", None),
                "session_id": getattr(event, "session_id", None),
                "conversation_id": getattr(event, "conversation_id", None),
                "tool_call_id": call_id,
                "turn_id": getattr(event, "turn_id", None),
                "api_request_id": getattr(event, "api_request_id", None),
            })

            authorization = bridge.authorize_tool(
                agent=agent,
                tool_identity=tool_identity,
                event_id=call_id,
                timestamp=_utc_now(),
                input_fingerprint=json_fingerprint(dict(event.args)),
                metadata=metadata,
            )

            if authorization.allowed:
                pending[call_id] = authorization.ledger_event.event_id

            # Commit authorization or denial before Hermes dispatches.
            _persist_state(services.state, bridge.ledger, pending)

            if not authorization.allowed:
                return ToolBlock(message=_BLOCK_MESSAGE)

            return None

        except Exception:
            _LOGGER.exception(
                "Hermes Epistemic pre-dispatch authorization failed."
            )
            return ToolBlock(message=_BLOCK_MESSAGE)


@plugin.on(tool.finished)
def record_tool_result(
    context: HookContext,
    event: Any,
) -> None:
    """Record the result of a tool call already handled by Hermes."""
    with _STATE_LOCK:
        try:
            call_id = getattr(event, "tool_call_id", None)
            if not isinstance(call_id, str) or not call_id:
                return

            services = context.services
            ledger, pending = _restore_state(services.state)
            authorization_event_id = pending.get(call_id)
            if authorization_event_id is None:
                return

            config = _load_configuration(services.settings)
            bridge, _agent, _tool_identities = _build_bridge(
                config,
                ledger,
            )

            authorization_event = ledger.get(authorization_event_id)
            if authorization_event is None:
                raise PluginStateError(
                    "Pending authorization event is missing from the ledger."
                )

            tool_name = getattr(event, "tool_name", None)
            if not isinstance(tool_name, str) or not tool_name:
                tool_name = "unknown"

            error_type = getattr(event, "error_type", None)
            error_message = getattr(event, "error_message", None)

            metadata = _safe_host_metadata({
                "host_tool_name": tool_name,
                "task_id": getattr(event, "task_id", None),
                "session_id": getattr(event, "session_id", None),
                "conversation_id": getattr(event, "conversation_id", None),
                "turn_id": getattr(event, "turn_id", None),
                "api_request_id": getattr(event, "api_request_id", None),
                "error_type": error_type,
                "error_message": error_message,
                "duration_ms": getattr(event, "duration_ms", None),
            })

            output_fingerprint: str | None
            try:
                output_fingerprint = json_fingerprint(event.result)
            except Exception:
                output_fingerprint = None
                metadata["output_fingerprint_available"] = False

            bridge.record_external_result(
                authorization_event=authorization_event,
                event_id=f"{call_id}.result",
                timestamp=_utc_now(),
                tool_name=tool_name,
                status=_normalize_status(
                    getattr(event, "status", None),
                    error_type,
                    error_message,
                ),
                output_fingerprint=output_fingerprint,
                metadata=metadata,
            )

            del pending[call_id]
            _persist_state(services.state, ledger, pending)

        except Exception:
            # The external action has already happened. A failed result
            # write cannot reverse it. Because the persisted state still
            # contains the pending correlation, a repeated finished event
            # can retry the append against the last committed ledger.
            _LOGGER.exception(
                "Hermes Epistemic result recording failed after tool dispatch."
            )
            return
