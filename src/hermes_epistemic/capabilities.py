
"""
Prime-backed capability assignments and deterministic authorization.

This module defines an explicit capability model for Hermes
Epistemic.

A prime number identifies a declared capability. It does not
independently establish authority or authorization.

Authorization is determined by comparing:

    - The trusted capability catalog.
    - The agent's explicit capability assignments.
    - The tool's declared capability requirements.

The registry is configuration owned by the bridge. Agents and
tool invocation payloads cannot modify it.

The module is independent of Hermes Agent and external
mathematical substrate libraries.

Design guarantees:

    - Deterministic prime validation for unsigned 64-bit integers.
    - Explicit capability definitions.
    - Explicit agent assignments.
    - Explicit tool requirements.
    - Unique prime assignments within a catalog.
    - Rejection of unknown capability references.
    - Complete requirement matching.
    - Fail-closed authorization decisions.
    - Immutable registry configuration.
    - Deterministic decision records.

Prime assignments are identifiers and configuration data.
They are not cryptographic credentials or signed attestations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

from .primitives import Identity


__all__ = [
    "MAX_CAPABILITY_PRIME",
    "CapabilityError",
    "InvalidPrimeError",
    "DuplicateCapabilityError",
    "UnknownCapabilityError",
    "CapabilityDecisionReason",
    "CapabilityDefinition",
    "AgentCapabilityAssignment",
    "ToolCapabilityRequirement",
    "AuthorizationDecision",
    "CapabilityRegistry",
    "is_prime",
]


MAX_CAPABILITY_PRIME: Final[int] = (1 << 64) - 1


class CapabilityError(ValueError):
    """Base exception for invalid capability configuration."""


class InvalidPrimeError(CapabilityError):
    """Raised when a capability prime is invalid."""


class DuplicateCapabilityError(CapabilityError):
    """Raised when a capability identity or prime is duplicated."""


class UnknownCapabilityError(CapabilityError):
    """Raised when a configuration references an unknown capability."""


class CapabilityDecisionReason(str, Enum):
    """Deterministic outcomes of a capability authorization check."""

    AUTHORIZED = "authorized"
    NO_ASSIGNMENT = "no_assignment"
    UNKNOWN_TOOL = "unknown_tool"
    MISSING_CAPABILITIES = "missing_capabilities"


# These bases make Miller-Rabin deterministic for all integers
# in the unsigned 64-bit range.
_MILLER_RABIN_BASES: Final[tuple[int, ...]] = (
    2,
    325,
    9375,
    28178,
    450775,
    9780504,
    1795265022,
)


def is_prime(value: int) -> bool:
    """
    Return whether value is prime.

    The implementation uses deterministic Miller-Rabin
    for unsigned 64-bit integers.

    Boolean values are rejected as integers.

    Values outside the supported range are rejected rather
    than receiving a potentially incorrect primality result.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidPrimeError(
            "Capability prime must be an integer."
        )

    if value < 2:
        return False

    if value > MAX_CAPABILITY_PRIME:
        raise InvalidPrimeError(
            "Capability prime exceeds the supported "
            "unsigned 64-bit range."
        )

    small_primes = (
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37,
    )

    for prime in small_primes:
        if value == prime:
            return True

        if value % prime == 0:
            return False

    # Write value - 1 as d * 2**s, with d odd.
    d = value - 1
    s = 0

    while d % 2 == 0:
        d //= 2
        s += 1

    for base in _MILLER_RABIN_BASES:
        base %= value

        if base == 0:
            continue

        result = pow(base, d, value)

        if result == 1 or result == value - 1:
            continue

        for _ in range(s - 1):
            result = pow(result, 2, value)

            if result == value - 1:
                break

        else:
            return False

    return True


def _validate_prime(value: int) -> None:
    """Require a valid capability prime."""

    if not is_prime(value):
        raise InvalidPrimeError(
            f"Capability value must be prime: {value!r}."
        )


def _validate_prime_tuple(
    values: tuple[int, ...],
    *,
    field_name: str,
) -> None:
    """Validate an immutable, sorted, unique prime collection."""

    if not isinstance(values, tuple):
        raise CapabilityError(
            f"{field_name} must be an immutable tuple."
        )

    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in values
    ):
        raise InvalidPrimeError(
            f"{field_name} must contain integers."
        )

    if values != tuple(sorted(values)):
        raise CapabilityError(
            f"{field_name} must be sorted in ascending order."
        )

    if len(values) != len(set(values)):
        raise CapabilityError(
            f"{field_name} cannot contain duplicates."
        )

    for value in values:
        _validate_prime(value)


@dataclass(frozen=True, slots=True)
class CapabilityDefinition:
    """
    Declare a capability and its prime-backed identity.

    The identity identifies the capability conceptually.

    The prime provides its arithmetic identifier.

    Neither field grants an agent authority.
    """

    identity: Identity
    prime: int

    def __post_init__(self) -> None:

        if not isinstance(self.identity, Identity):
            raise CapabilityError(
                "Capability identity must be an Identity."
            )

        _validate_prime(self.prime)


@dataclass(frozen=True, slots=True)
class AgentCapabilityAssignment:
    """
    Explicitly assign capabilities to an agent.

    Assignments are configuration records maintained by the
    trusted bridge authority.

    Agents cannot create or modify their own assignments.

    assignment_id identifies the assignment record.

    issued_by identifies the authority responsible for
    establishing the assignment.

    This data structure does not provide cryptographic
    authentication of that authority.
    """

    assignment_id: Identity
    agent: Identity
    issued_by: Identity
    primes: tuple[int, ...]

    def __post_init__(self) -> None:

        for name, value in (
            ("assignment_id", self.assignment_id),
            ("agent", self.agent),
            ("issued_by", self.issued_by),
        ):
            if not isinstance(value, Identity):
                raise CapabilityError(
                    f"{name} must be an Identity."
                )

        _validate_prime_tuple(
            self.primes,
            field_name="Assignment primes",
        )


@dataclass(frozen=True, slots=True)
class ToolCapabilityRequirement:
    """
    Declare the capabilities required by a tool.

    Requirements are part of trusted bridge configuration.

    An invocation cannot replace or weaken them.
    """

    tool: Identity
    required_primes: tuple[int, ...]

    def __post_init__(self) -> None:

        if not isinstance(self.tool, Identity):
            raise CapabilityError(
                "Tool identity must be an Identity."
            )

        _validate_prime_tuple(
            self.required_primes,
            field_name="Required primes",
        )


@dataclass(frozen=True, slots=True)
class AuthorizationDecision:
    """
    Immutable record of a capability authorization decision.

    The decision explains whether the agent satisfies the
    declared requirements of a tool.

    It records capability comparison only. Additional bridge
    guards may still deny an otherwise authorized operation.
    """

    agent: Identity
    tool: Identity
    allowed: bool
    reason: CapabilityDecisionReason
    required_primes: tuple[int, ...]
    assigned_primes: tuple[int, ...]
    missing_primes: tuple[int, ...]

    def __post_init__(self) -> None:

        if not isinstance(self.agent, Identity):
            raise CapabilityError(
                "Decision agent must be an Identity."
            )

        if not isinstance(self.tool, Identity):
            raise CapabilityError(
                "Decision tool must be an Identity."
            )

        if not isinstance(self.allowed, bool):
            raise CapabilityError(
                "Decision allowed field must be boolean."
            )

        if not isinstance(self.reason, CapabilityDecisionReason):
            raise CapabilityError(
                "Decision reason must be a CapabilityDecisionReason."
            )

        _validate_prime_tuple(
            self.required_primes,
            field_name="Decision required primes",
        )

        _validate_prime_tuple(
            self.assigned_primes,
            field_name="Decision assigned primes",
        )

        _validate_prime_tuple(
            self.missing_primes,
            field_name="Decision missing primes",
        )

        expected_missing = tuple(
            prime
            for prime in self.required_primes
            if prime not in self.assigned_primes
        )

        if self.missing_primes != expected_missing:
            raise CapabilityError(
                "Decision missing primes do not match "
                "the requirement comparison."
            )

        if self.allowed != (
            self.reason is CapabilityDecisionReason.AUTHORIZED
        ):
            raise CapabilityError(
                "Decision authorization flag and reason disagree."
            )

        if self.allowed and self.missing_primes:
            raise CapabilityError(
                "An authorized decision cannot have missing capabilities."
            )

        if (
            self.reason is CapabilityDecisionReason.MISSING_CAPABILITIES
            and not self.missing_primes
        ):
            raise CapabilityError(
                "Missing-capabilities decision requires missing primes."
            )

        if (
            self.reason is CapabilityDecisionReason.NO_ASSIGNMENT
            and self.assigned_primes
        ):
            raise CapabilityError(
                "No-assignment decision cannot contain assigned primes."
            )


@dataclass(frozen=True, slots=True)
class CapabilityRegistry:
    """
    Immutable capability catalog, assignments, and tool requirements.

    The registry is the authority boundary for capability
    configuration within the bridge.

    It combines multiple explicit assignments for the same
    agent by taking their set union.

    It does not accept capability assignments from invocation
    payloads.

    Construct a new registry to change configuration.
    Existing registry instances remain unchanged.
    """

    definitions: tuple[CapabilityDefinition, ...]
    assignments: tuple[AgentCapabilityAssignment, ...]
    requirements: tuple[ToolCapabilityRequirement, ...]

    def __post_init__(self) -> None:

        if not isinstance(self.definitions, tuple):
            raise CapabilityError(
                "Capability definitions must be a tuple."
            )

        if not isinstance(self.assignments, tuple):
            raise CapabilityError(
                "Capability assignments must be a tuple."
            )

        if not isinstance(self.requirements, tuple):
            raise CapabilityError(
                "Tool requirements must be a tuple."
            )

        definition_identities: set[Identity] = set()
        definition_primes: set[int] = set()

        for definition in self.definitions:

            if not isinstance(definition, CapabilityDefinition):
                raise CapabilityError(
                    "Registry definitions must contain "
                    "CapabilityDefinition records."
                )

            if definition.identity in definition_identities:
                raise DuplicateCapabilityError(
                    f"Duplicate capability identity: "
                    f"{definition.identity}."
                )

            if definition.prime in definition_primes:
                raise DuplicateCapabilityError(
                    f"Duplicate capability prime: "
                    f"{definition.prime}."
                )

            definition_identities.add(definition.identity)
            definition_primes.add(definition.prime)

        assignment_ids: set[Identity] = set()

        for assignment in self.assignments:

            if not isinstance(
                assignment,
                AgentCapabilityAssignment,
            ):
                raise CapabilityError(
                    "Registry assignments must contain "
                    "AgentCapabilityAssignment records."
                )

            if assignment.assignment_id in assignment_ids:
                raise DuplicateCapabilityError(
                    f"Duplicate assignment identity: "
                    f"{assignment.assignment_id}."
                )

            assignment_ids.add(assignment.assignment_id)

            unknown = (
                set(assignment.primes) - definition_primes
            )

            if unknown:
                raise UnknownCapabilityError(
                    "Assignment references undefined capability "
                    f"primes: {tuple(sorted(unknown))}."
                )

        requirement_tools: set[Identity] = set()

        for requirement in self.requirements:

            if not isinstance(
                requirement,
                ToolCapabilityRequirement,
            ):
                raise CapabilityError(
                    "Registry requirements must contain "
                    "ToolCapabilityRequirement records."
                )

            if requirement.tool in requirement_tools:
                raise DuplicateCapabilityError(
                    f"Duplicate tool requirement: "
                    f"{requirement.tool}."
                )

            requirement_tools.add(requirement.tool)

            unknown = (
                set(requirement.required_primes)
                - definition_primes
            )

            if unknown:
                raise UnknownCapabilityError(
                    "Tool requirement references undefined "
                    f"capability primes: {tuple(sorted(unknown))}."
                )

    @property
    def capability_count(self) -> int:
        """Return the number of declared capabilities."""
        return len(self.definitions)

    @property
    def assignment_count(self) -> int:
        """Return the number of explicit assignment records."""
        return len(self.assignments)

    @property
    def tool_count(self) -> int:
        """Return the number of registered tool requirements."""
        return len(self.requirements)

    def definition_for_prime(
        self,
        prime: int,
    ) -> CapabilityDefinition | None:
        """Find a declared capability by its prime identifier."""

        for definition in self.definitions:
            if definition.prime == prime:
                return definition

        return None

    def definition_for_identity(
        self,
        identity: Identity,
    ) -> CapabilityDefinition | None:
        """Find a declared capability by its identity."""

        for definition in self.definitions:
            if definition.identity == identity:
                return definition

        return None

    def assigned_primes_for(
        self,
        agent: Identity,
    ) -> tuple[int, ...]:
        """
        Return the sorted union of explicitly assigned primes.

        An agent with no assignment receives an empty tuple.
        """

        if not isinstance(agent, Identity):
            raise CapabilityError(
                "Agent lookup requires an Identity."
            )

        assigned: set[int] = set()

        for assignment in self.assignments:
            if assignment.agent == agent:
                assigned.update(assignment.primes)

        return tuple(sorted(assigned))

    def requirement_for(
        self,
        tool: Identity,
    ) -> ToolCapabilityRequirement | None:
        """Find the declared requirement for a tool."""

        if not isinstance(tool, Identity):
            raise CapabilityError(
                "Tool lookup requires an Identity."
            )

        for requirement in self.requirements:
            if requirement.tool == tool:
                return requirement

        return None

    def authorize(
        self,
        agent: Identity,
        tool: Identity,
    ) -> AuthorizationDecision:
        """
        Evaluate whether an agent satisfies a tool's requirements.

        Authorization is granted only when:

            1. The agent has at least one explicit assignment.
            2. The tool has a registered requirement.
            3. Every required prime is explicitly assigned.

        The result is a capability decision, not a complete
        execution authorization decision. Other bridge guards
        must still be evaluated independently.
        """

        if not isinstance(agent, Identity):
            raise CapabilityError(
                "Authorization requires an agent Identity."
            )

        if not isinstance(tool, Identity):
            raise CapabilityError(
                "Authorization requires a tool Identity."
            )

        assignments = tuple(
            assignment
            for assignment in self.assignments
            if assignment.agent == agent
        )

        assigned = self.assigned_primes_for(agent)

        requirement = self.requirement_for(tool)

        if requirement is None:
            return AuthorizationDecision(
                agent=agent,
                tool=tool,
                allowed=False,
                reason=CapabilityDecisionReason.UNKNOWN_TOOL,
                required_primes=(),
                assigned_primes=assigned,
                missing_primes=(),
            )

        required = requirement.required_primes

        missing = tuple(
            prime
            for prime in required
            if prime not in assigned
        )

        if not assignments:
            return AuthorizationDecision(
                agent=agent,
                tool=tool,
                allowed=False,
                reason=CapabilityDecisionReason.NO_ASSIGNMENT,
                required_primes=required,
                assigned_primes=(),
                missing_primes=missing,
            )

        if missing:
            return AuthorizationDecision(
                agent=agent,
                tool=tool,
                allowed=False,
                reason=CapabilityDecisionReason.MISSING_CAPABILITIES,
                required_primes=required,
                assigned_primes=assigned,
                missing_primes=missing,
            )

        return AuthorizationDecision(
            agent=agent,
            tool=tool,
            allowed=True,
            reason=CapabilityDecisionReason.AUTHORIZED,
            required_primes=required,
            assigned_primes=assigned,
            missing_primes=(),
        )
