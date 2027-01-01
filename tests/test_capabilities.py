
"""Tests for Hermes Epistemic capability authorization."""

import unittest

from hermes_epistemic.capabilities import (
    MAX_CAPABILITY_PRIME,
    AgentCapabilityAssignment,
    AuthorizationDecision,
    CapabilityDecisionReason,
    CapabilityDefinition,
    CapabilityError,
    CapabilityRegistry,
    DuplicateCapabilityError,
    InvalidPrimeError,
    ToolCapabilityRequirement,
    UnknownCapabilityError,
    is_prime,
)

from hermes_epistemic.primitives import Identity


def identity(namespace: str, identifier: str) -> Identity:
    return Identity(namespace, identifier)


class TestPrimality(unittest.TestCase):

    def test_small_primes(self):
        for value in (2, 3, 5, 7, 11, 13, 17, 19):
            with self.subTest(value=value):
                self.assertTrue(is_prime(value))

    def test_small_composite_numbers(self):
        for value in (4, 6, 8, 9, 10, 12, 15, 21, 25):
            with self.subTest(value=value):
                self.assertFalse(is_prime(value))

    def test_zero_and_one_are_not_prime(self):
        self.assertFalse(is_prime(0))
        self.assertFalse(is_prime(1))

    def test_large_prime(self):
        self.assertTrue(
            is_prime(18446744073709551557)
        )

    def test_large_composite(self):
        self.assertFalse(
            is_prime(18446744073709551615)
        )

    def test_rejects_boolean(self):
        with self.assertRaises(InvalidPrimeError):
            is_prime(True)

    def test_rejects_float(self):
        with self.assertRaises(InvalidPrimeError):
            is_prime(7.0)

    def test_rejects_string(self):
        with self.assertRaises(InvalidPrimeError):
            is_prime("7")

    def test_rejects_out_of_range_integer(self):
        with self.assertRaises(InvalidPrimeError):
            is_prime(MAX_CAPABILITY_PRIME + 1)


class TestCapabilityDefinition(unittest.TestCase):

    def test_creates_valid_definition(self):
        definition = CapabilityDefinition(
            identity=identity("capability", "read"),
            prime=2,
        )

        self.assertEqual(definition.prime, 2)
        self.assertEqual(
            definition.identity,
            identity("capability", "read"),
        )

    def test_rejects_composite_prime(self):
        with self.assertRaises(InvalidPrimeError):
            CapabilityDefinition(
                identity=identity("capability", "read"),
                prime=9,
            )

    def test_rejects_invalid_identity(self):
        with self.assertRaises(CapabilityError):
            CapabilityDefinition(
                identity="capability:read",
                prime=2,
            )


class TestAgentCapabilityAssignment(unittest.TestCase):

    def test_creates_valid_assignment(self):
        assignment = AgentCapabilityAssignment(
            assignment_id=identity("assignment", "001"),
            agent=identity("agent", "hermes-001"),
            issued_by=identity("authority", "root"),
            primes=(2, 3, 5),
        )

        self.assertEqual(
            assignment.primes,
            (2, 3, 5),
        )

    def test_rejects_unsorted_primes(self):
        with self.assertRaises(CapabilityError):
            AgentCapabilityAssignment(
                assignment_id=identity("assignment", "001"),
                agent=identity("agent", "hermes-001"),
                issued_by=identity("authority", "root"),
                primes=(5, 2, 3),
            )

    def test_rejects_duplicate_primes(self):
        with self.assertRaises(CapabilityError):
            AgentCapabilityAssignment(
                assignment_id=identity("assignment", "001"),
                agent=identity("agent", "hermes-001"),
                issued_by=identity("authority", "root"),
                primes=(2, 2, 3),
            )

    def test_rejects_mutable_prime_collection(self):
        with self.assertRaises(CapabilityError):
            AgentCapabilityAssignment(
                assignment_id=identity("assignment", "001"),
                agent=identity("agent", "hermes-001"),
                issued_by=identity("authority", "root"),
                primes=[2, 3],
            )

    def test_allows_empty_assignment(self):
        assignment = AgentCapabilityAssignment(
            assignment_id=identity("assignment", "001"),
            agent=identity("agent", "hermes-001"),
            issued_by=identity("authority", "root"),
            primes=(),
        )

        self.assertEqual(assignment.primes, ())


class TestToolCapabilityRequirement(unittest.TestCase):

    def test_creates_valid_requirement(self):
        requirement = ToolCapabilityRequirement(
            tool=identity("tool", "read-file"),
            required_primes=(2, 3),
        )

        self.assertEqual(
            requirement.required_primes,
            (2, 3),
        )

    def test_rejects_unsorted_requirements(self):
        with self.assertRaises(CapabilityError):
            ToolCapabilityRequirement(
                tool=identity("tool", "read-file"),
                required_primes=(3, 2),
            )

    def test_rejects_invalid_prime(self):
        with self.assertRaises(InvalidPrimeError):
            ToolCapabilityRequirement(
                tool=identity("tool", "read-file"),
                required_primes=(4,),
            )

    def test_allows_no_required_capabilities(self):
        requirement = ToolCapabilityRequirement(
            tool=identity("tool", "public-read"),
            required_primes=(),
        )

        self.assertEqual(
            requirement.required_primes,
            (),
        )


class TestCapabilityRegistry(unittest.TestCase):

    def setUp(self):
        self.read = CapabilityDefinition(
            identity=identity("capability", "read"),
            prime=2,
        )

        self.write = CapabilityDefinition(
            identity=identity("capability", "write"),
            prime=3,
        )

        self.execute = CapabilityDefinition(
            identity=identity("capability", "execute"),
            prime=5,
        )

        self.agent = identity("agent", "hermes-001")
        self.authority = identity("authority", "root")
        self.tool = identity("tool", "read-file")

        self.assignment = AgentCapabilityAssignment(
            assignment_id=identity("assignment", "001"),
            agent=self.agent,
            issued_by=self.authority,
            primes=(2, 3),
        )

        self.requirement = ToolCapabilityRequirement(
            tool=self.tool,
            required_primes=(2,),
        )

        self.registry = CapabilityRegistry(
            definitions=(
                self.read,
                self.write,
                self.execute,
            ),
            assignments=(self.assignment,),
            requirements=(self.requirement,),
        )

    def test_registry_counts(self):
        self.assertEqual(self.registry.capability_count, 3)
        self.assertEqual(self.registry.assignment_count, 1)
        self.assertEqual(self.registry.tool_count, 1)

    def test_lookup_by_prime(self):
        result = self.registry.definition_for_prime(3)

        self.assertEqual(result, self.write)

    def test_unknown_prime_returns_none(self):
        self.assertIsNone(
            self.registry.definition_for_prime(7)
        )

    def test_lookup_by_identity(self):
        result = self.registry.definition_for_identity(
            identity("capability", "execute")
        )

        self.assertEqual(result, self.execute)

    def test_unknown_identity_returns_none(self):
        self.assertIsNone(
            self.registry.definition_for_identity(
                identity("capability", "unknown")
            )
        )

    def test_rejects_duplicate_capability_identity(self):
        duplicate = CapabilityDefinition(
            identity=identity("capability", "read"),
            prime=7,
        )

        with self.assertRaises(DuplicateCapabilityError):
            CapabilityRegistry(
                definitions=(self.read, duplicate),
                assignments=(),
                requirements=(),
            )

    def test_rejects_duplicate_capability_prime(self):
        duplicate = CapabilityDefinition(
            identity=identity("capability", "another"),
            prime=2,
        )

        with self.assertRaises(DuplicateCapabilityError):
            CapabilityRegistry(
                definitions=(self.read, duplicate),
                assignments=(),
                requirements=(),
            )

    def test_rejects_duplicate_assignment_identity(self):
        duplicate = AgentCapabilityAssignment(
            assignment_id=self.assignment.assignment_id,
            agent=identity("agent", "hermes-002"),
            issued_by=self.authority,
            primes=(2,),
        )

        with self.assertRaises(DuplicateCapabilityError):
            CapabilityRegistry(
                definitions=(self.read,),
                assignments=(self.assignment, duplicate),
                requirements=(),
            )

    def test_rejects_duplicate_tool_requirement(self):
        with self.assertRaises(DuplicateCapabilityError):
            CapabilityRegistry(
                definitions=(self.read,),
                assignments=(),
                requirements=(
                    self.requirement,
                    self.requirement,
                ),
            )

    def test_rejects_unknown_assigned_prime(self):
        invalid_assignment = AgentCapabilityAssignment(
            assignment_id=identity("assignment", "002"),
            agent=self.agent,
            issued_by=self.authority,
            primes=(7,),
        )

        with self.assertRaises(UnknownCapabilityError):
            CapabilityRegistry(
                definitions=(self.read,),
                assignments=(invalid_assignment,),
                requirements=(),
            )

    def test_rejects_unknown_required_prime(self):
        invalid_requirement = ToolCapabilityRequirement(
            tool=self.tool,
            required_primes=(7,),
        )

        with self.assertRaises(UnknownCapabilityError):
            CapabilityRegistry(
                definitions=(self.read,),
                assignments=(),
                requirements=(invalid_requirement,),
            )

    def test_rejects_mutable_registry_collections(self):
        with self.assertRaises(CapabilityError):
            CapabilityRegistry(
                definitions=[self.read],
                assignments=(),
                requirements=(),
            )

    def test_assigned_primes_are_sorted(self):
        self.assertEqual(
            self.registry.assigned_primes_for(self.agent),
            (2, 3),
        )

    def test_multiple_assignments_are_combined(self):
        additional = AgentCapabilityAssignment(
            assignment_id=identity("assignment", "002"),
            agent=self.agent,
            issued_by=self.authority,
            primes=(5,),
        )

        registry = CapabilityRegistry(
            definitions=(
                self.read,
                self.write,
                self.execute,
            ),
            assignments=(
                self.assignment,
                additional,
            ),
            requirements=(),
        )

        self.assertEqual(
            registry.assigned_primes_for(self.agent),
            (2, 3, 5),
        )

    def test_unknown_agent_has_no_assignments(self):
        self.assertEqual(
            self.registry.assigned_primes_for(
                identity("agent", "unknown")
            ),
            (),
        )


class TestAuthorization(unittest.TestCase):

    def setUp(self):
        definitions = (
            CapabilityDefinition(
                identity("capability", "read"),
                2,
            ),
            CapabilityDefinition(
                identity("capability", "write"),
                3,
            ),
            CapabilityDefinition(
                identity("capability", "execute"),
                5,
            ),
        )

        self.agent = identity("agent", "hermes-001")
        self.authority = identity("authority", "root")
        self.read_tool = identity("tool", "read-file")
        self.write_tool = identity("tool", "write-file")

        assignment = AgentCapabilityAssignment(
            assignment_id=identity("assignment", "001"),
            agent=self.agent,
            issued_by=self.authority,
            primes=(2,),
        )

        requirements = (
            ToolCapabilityRequirement(
                tool=self.read_tool,
                required_primes=(2,),
            ),
            ToolCapabilityRequirement(
                tool=self.write_tool,
                required_primes=(2, 3),
            ),
        )

        self.registry = CapabilityRegistry(
            definitions=definitions,
            assignments=(assignment,),
            requirements=requirements,
        )

    def test_authorizes_satisfied_requirement(self):
        decision = self.registry.authorize(
            self.agent,
            self.read_tool,
        )

        self.assertTrue(decision.allowed)
        self.assertEqual(
            decision.reason,
            CapabilityDecisionReason.AUTHORIZED,
        )

    def test_denies_missing_capability(self):
        decision = self.registry.authorize(
            self.agent,
            self.write_tool,
        )

        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.reason,
            CapabilityDecisionReason.MISSING_CAPABILITIES,
        )

        self.assertEqual(
            decision.missing_primes,
            (3,),
        )

    def test_denies_unknown_tool(self):
        decision = self.registry.authorize(
            self.agent,
            identity("tool", "unknown"),
        )

        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.reason,
            CapabilityDecisionReason.UNKNOWN_TOOL,
        )

    def test_denies_agent_without_assignment(self):
        unknown_agent = identity("agent", "unassigned")

        decision = self.registry.authorize(
            unknown_agent,
            self.read_tool,
        )

        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.reason,
            CapabilityDecisionReason.NO_ASSIGNMENT,
        )

    def test_empty_requirement_still_requires_assignment(self):
        public_tool = identity("tool", "public-read")

        registry = CapabilityRegistry(
            definitions=(
                CapabilityDefinition(
                    identity("capability", "read"),
                    2,
                ),
            ),
            assignments=(),
            requirements=(
                ToolCapabilityRequirement(
                    tool=public_tool,
                    required_primes=(),
                ),
            ),
        )

        decision = registry.authorize(
            self.agent,
            public_tool,
        )

        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.reason,
            CapabilityDecisionReason.NO_ASSIGNMENT,
        )

    def test_empty_requirement_allows_assigned_agent(self):
        public_tool = identity("tool", "public-read")

        registry = CapabilityRegistry(
            definitions=(
                CapabilityDefinition(
                    identity("capability", "read"),
                    2,
                ),
            ),
            assignments=(
                AgentCapabilityAssignment(
                    assignment_id=identity("assignment", "001"),
                    agent=self.agent,
                    issued_by=self.authority,
                    primes=(2,),
                ),
            ),
            requirements=(
                ToolCapabilityRequirement(
                    tool=public_tool,
                    required_primes=(),
                ),
            ),
        )

        decision = registry.authorize(
            self.agent,
            public_tool,
        )

        self.assertTrue(decision.allowed)

    def test_agent_cannot_supply_extra_capabilities(self):
        # The registry is the only source of assignments.
        # An invocation does not accept an additional prime list.
        decision = self.registry.authorize(
            self.agent,
            self.write_tool,
        )

        self.assertEqual(
            decision.assigned_primes,
            (2,),
        )

        self.assertEqual(
            decision.missing_primes,
            (3,),
        )

    def test_authorization_is_deterministic(self):
        first = self.registry.authorize(
            self.agent,
            self.read_tool,
        )

        second = self.registry.authorize(
            self.agent,
            self.read_tool,
        )

        self.assertEqual(first, second)


class TestAuthorizationDecision(unittest.TestCase):

    def setUp(self):
        self.agent = identity("agent", "hermes-001")
        self.tool = identity("tool", "read-file")

    def test_rejects_mutable_prime_collection(self):
        with self.assertRaises(CapabilityError):
            AuthorizationDecision(
                agent=self.agent,
                tool=self.tool,
                allowed=True,
                reason=CapabilityDecisionReason.AUTHORIZED,
                required_primes=[2],
                assigned_primes=(2,),
                missing_primes=(),
            )

    def test_rejects_inconsistent_missing_primes(self):
        with self.assertRaises(CapabilityError):
            AuthorizationDecision(
                agent=self.agent,
                tool=self.tool,
                allowed=False,
                reason=CapabilityDecisionReason.MISSING_CAPABILITIES,
                required_primes=(2, 3),
                assigned_primes=(2,),
                missing_primes=(),
            )

    def test_rejects_authorized_decision_with_missing_capability(self):
        with self.assertRaises(CapabilityError):
            AuthorizationDecision(
                agent=self.agent,
                tool=self.tool,
                allowed=True,
                reason=CapabilityDecisionReason.AUTHORIZED,
                required_primes=(2, 3),
                assigned_primes=(2,),
                missing_primes=(3,),
            )

    def test_rejects_disagreement_between_flag_and_reason(self):
        with self.assertRaises(CapabilityError):
            AuthorizationDecision(
                agent=self.agent,
                tool=self.tool,
                allowed=True,
                reason=CapabilityDecisionReason.MISSING_CAPABILITIES,
                required_primes=(2,),
                assigned_primes=(),
                missing_primes=(2,),
            )


if __name__ == "__main__":
    unittest.main()
