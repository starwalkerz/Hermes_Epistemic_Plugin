
"""
Finite information-loss auditing for Hermes Epistemic.

This module evaluates finite deterministic mappings against finite
probability distributions supplied by Zeta_Transformation.

It preserves exact probability masses through the transformation
and measures Shannon entropy in bits.

The audit distinguishes quantitative information loss from
semantic preservation. Entropy measurements do not establish
that meaning, interpretation, or utility has been preserved.

No external runtime dependencies are required.
"""

from __future__ import annotations

import hashlib
import json
import math

from dataclasses import dataclass
from typing import Any

from transformation.information import FiniteDistribution
from transformation.primitives import FiniteMapping


AUDIT_TOLERANCE_BITS = 1e-12


class EntropyAuditError(ValueError):
    """Raised when an information-loss audit cannot be performed."""


def _finite_number(value: object, name: str) -> float:
    """
    Validate and normalize a finite numeric measurement.

    Boolean values are explicitly rejected because bool is a
    subclass of int in Python.
    """

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
    ):
        raise EntropyAuditError(
            f"{name} must be a finite number."
        )

    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EntropyAuditError(
            f"{name} must be a finite number."
        ) from exc

    if not math.isfinite(normalized):
        raise EntropyAuditError(
            f"{name} must be a finite number."
        )

    return normalized


def _finite_support(
    values: object,
    name: str,
) -> tuple[Any, ...]:
    """
    Validate a finite collection of distinct hashable outcomes.

    A support collection must be iterable, non-empty, and contain
    no duplicate outcomes.
    """

    if isinstance(values, (str, bytes)):
        raise EntropyAuditError(
            f"{name} must be a finite collection of outcomes."
        )

    try:
        items = tuple(values)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise EntropyAuditError(
            f"{name} must be a finite collection of outcomes."
        ) from exc

    if not items:
        raise EntropyAuditError(
            f"{name} must not be empty."
        )

    try:
        unique_items = set(items)
    except TypeError as exc:
        raise EntropyAuditError(
            f"{name} must contain hashable outcomes."
        ) from exc

    if len(unique_items) != len(items):
        raise EntropyAuditError(
            f"{name} must not contain duplicate outcomes."
        )

    return items


def _validate_entropy_bound(
    entropy: float,
    support_size: int,
    name: str,
) -> None:
    """
    Verify the Shannon entropy upper bound.

    For a finite distribution:

        0 <= H(X) <= log2(|support(X)|)

    A small numerical tolerance accommodates floating-point
    logarithm calculations.
    """

    if entropy < -AUDIT_TOLERANCE_BITS:
        raise EntropyAuditError(
            f"{name} cannot be negative."
        )

    maximum_entropy = math.log2(support_size)

    if entropy > maximum_entropy + AUDIT_TOLERANCE_BITS:
        raise EntropyAuditError(
            f"{name} exceeds the maximum entropy of its support."
        )


@dataclass(frozen=True, slots=True)
class EntropyAudit:
    """
    Immutable result of a finite information-loss audit.

    Entropy values are measured in bits.

    The underlying probability distributions retain their exact
    rational probability masses. Entropy measurements are floating
    point values because Shannon entropy uses logarithms.

    evidence_kind identifies the appropriate SourceKernel evidence
    classification. It does not construct or assert SourceKernel
    evidence independently.
    """

    source_entropy_bits: float
    compressed_entropy_bits: float
    information_loss_bits: float
    source_support_size: int
    compressed_support_size: int
    evidence_kind: str = "measurement"

    def __post_init__(self) -> None:
        source_entropy = _finite_number(
            self.source_entropy_bits,
            "Source entropy",
        )

        compressed_entropy = _finite_number(
            self.compressed_entropy_bits,
            "Compressed entropy",
        )

        information_loss = _finite_number(
            self.information_loss_bits,
            "Information loss",
        )

        if source_entropy < 0:
            raise EntropyAuditError(
                "Source entropy cannot be negative."
            )

        if compressed_entropy < 0:
            raise EntropyAuditError(
                "Compressed entropy cannot be negative."
            )

        if information_loss < 0:
            raise EntropyAuditError(
                "Information loss cannot be negative."
            )

        if (
            isinstance(self.source_support_size, bool)
            or not isinstance(self.source_support_size, int)
            or self.source_support_size < 1
        ):
            raise EntropyAuditError(
                "Source support size must be a positive integer."
            )

        if (
            isinstance(self.compressed_support_size, bool)
            or not isinstance(self.compressed_support_size, int)
            or self.compressed_support_size < 1
        ):
            raise EntropyAuditError(
                "Compressed support size must be a positive integer."
            )

        if self.compressed_support_size > self.source_support_size:
            raise EntropyAuditError(
                "A deterministic mapping cannot increase support size."
            )

        if self.evidence_kind != "measurement":
            raise EntropyAuditError(
                "Entropy audit evidence must use measurement classification."
            )

        _validate_entropy_bound(
            source_entropy,
            self.source_support_size,
            "Source entropy",
        )

        _validate_entropy_bound(
            compressed_entropy,
            self.compressed_support_size,
            "Compressed entropy",
        )

        expected_loss = source_entropy - compressed_entropy

        if expected_loss < -AUDIT_TOLERANCE_BITS:
            raise EntropyAuditError(
                "A deterministic mapping cannot increase Shannon entropy."
            )

        if not math.isclose(
            information_loss,
            max(0.0, expected_loss),
            rel_tol=1e-12,
            abs_tol=AUDIT_TOLERANCE_BITS,
        ):
            raise EntropyAuditError(
                "Information loss does not match the entropy difference."
            )

        if information_loss == 0:
            information_loss = 0.0

        object.__setattr__(
            self,
            "source_entropy_bits",
            source_entropy,
        )

        object.__setattr__(
            self,
            "compressed_entropy_bits",
            compressed_entropy,
        )

        object.__setattr__(
            self,
            "information_loss_bits",
            information_loss,
        )

    @property
    def preserves_information(self) -> bool:
        """
        Return whether measured information loss is numerically zero.

        This property makes no claim about semantic preservation.
        """

        return math.isclose(
            self.information_loss_bits,
            0.0,
            rel_tol=0.0,
            abs_tol=AUDIT_TOLERANCE_BITS,
        )

    @property
    def is_semantically_preserving(self) -> None:
        """
        Semantic preservation cannot be determined by entropy alone.
        """

        return None

    def to_dict(self) -> dict[str, Any]:
        """
        Return a JSON-compatible representation.

        All fields are explicitly represented so that the
        serialization contract remains stable.
        """

        return {
            "source_entropy_bits": self.source_entropy_bits,
            "compressed_entropy_bits": self.compressed_entropy_bits,
            "information_loss_bits": self.information_loss_bits,
            "source_support_size": self.source_support_size,
            "compressed_support_size": self.compressed_support_size,
            "evidence_kind": self.evidence_kind,
            "preserves_information": self.preserves_information,
            "semantic_preservation_established": False,
        }

    def canonical_json(self) -> str:
        """Serialize the audit result deterministically."""

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @property
    def fingerprint(self) -> str:
        """
        Return a SHA-256 fingerprint of the canonical audit result.

        The fingerprint identifies the recorded measurements.
        It does not establish their authenticity or accuracy.
        """

        return hashlib.sha256(
            self.canonical_json().encode("utf-8"),
        ).hexdigest()


def audit_compression(
    distribution: FiniteDistribution,
    mapping: FiniteMapping,
) -> EntropyAudit:
    """
    Measure information loss under a finite deterministic mapping.

    The mapping must be defined for every outcome in the
    distribution's support.

    The operation is:

        H(X)
        H(f(X))
        L(f) = H(X) - H(f(X))

    Probability aggregation is performed by the existing
    Zeta_Transformation implementation.

    No semantic-preservation claim is inferred.
    """

    if not isinstance(distribution, FiniteDistribution):
        raise EntropyAuditError(
            "distribution must be a FiniteDistribution."
        )

    if not isinstance(mapping, FiniteMapping):
        raise EntropyAuditError(
            "mapping must be a FiniteMapping."
        )

    try:
        support = _finite_support(
            distribution.support,
            "Distribution support",
        )

        domain = _finite_support(
            mapping.domain,
            "Mapping domain",
        )

        support_set = set(support)
        domain_set = set(domain)

        if not support_set.issubset(domain_set):
            raise EntropyAuditError(
                "Compression mapping does not cover the complete "
                "distribution support."
            )

        compressed = distribution.pushforward(mapping)

        compressed_support = _finite_support(
            compressed.support,
            "Compressed distribution support",
        )

        source_entropy = _finite_number(
            distribution.entropy,
            "Source entropy",
        )

        compressed_entropy = _finite_number(
            compressed.entropy,
            "Compressed entropy",
        )

        information_loss = _finite_number(
            distribution.information_loss(mapping),
            "Information loss",
        )

    except EntropyAuditError:
        raise

    except Exception as exc:
        raise EntropyAuditError(
            "Unable to evaluate the finite information transformation."
        ) from exc

    if len(compressed_support) > len(support):
        raise EntropyAuditError(
            "A deterministic mapping cannot increase support size."
        )

    _validate_entropy_bound(
        source_entropy,
        len(support),
        "Source entropy",
    )

    _validate_entropy_bound(
        compressed_entropy,
        len(compressed_support),
        "Compressed entropy",
    )

    if information_loss < -AUDIT_TOLERANCE_BITS:
        raise EntropyAuditError(
            "Information loss cannot be negative for a deterministic "
            "finite mapping."
        )

    if information_loss < 0:
        information_loss = 0.0

    expected_loss = source_entropy - compressed_entropy

    if expected_loss < -AUDIT_TOLERANCE_BITS:
        raise EntropyAuditError(
            "A deterministic mapping cannot increase Shannon entropy."
        )

    if not math.isclose(
        information_loss,
        max(0.0, expected_loss),
        rel_tol=1e-12,
        abs_tol=AUDIT_TOLERANCE_BITS,
    ):
        raise EntropyAuditError(
            "The transformation returned inconsistent entropy measurements."
        )

    return EntropyAudit(
        source_entropy_bits=source_entropy,
        compressed_entropy_bits=compressed_entropy,
        information_loss_bits=information_loss,
        source_support_size=len(support),
        compressed_support_size=len(compressed_support),
    )
