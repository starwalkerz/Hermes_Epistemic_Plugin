
"""
Foundational primitives for Hermes Epistemic.

This module defines immutable JSON-compatible values, canonical
serialization, namespace-qualified identities, and explicit
schema and contract versions.

The primitives are independent of Hermes Agent and all external
substrate libraries.

Design guarantees:

    - Immutable normalized JSON values.
    - Deterministic object-key ordering.
    - Rejection of cyclic structures.
    - Rejection of unsupported Python objects.
    - Rejection of non-finite floating-point values.
    - Namespace-qualified identities.
    - Explicit semantic version validation.
    - Deterministic JSON serialization and SHA-256 fingerprints.

These primitives establish representation and identity only.
They do not establish authorization, provenance, truth, or trust.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TypeAlias


__all__ = [
    "FrozenObject",
    "FrozenJson",
    "JsonValue",
    "Identity",
    "Version",
    "VersionPair",
    "freeze_json",
    "thaw_json",
    "canonical_json",
    "json_fingerprint",
]


class PrimitiveError(ValueError):
    """Base exception for invalid primitive representations."""


class InvalidJsonValueError(PrimitiveError):
    """Raised when a value cannot be represented as JSON."""


class InvalidIdentityError(PrimitiveError):
    """Raised when a namespace-qualified identity is invalid."""


class InvalidVersionError(PrimitiveError):
    """Raised when a semantic version is invalid."""


@dataclass(frozen=True, slots=True)
class FrozenObject(Mapping[str, "FrozenJson"]):
    """
    Immutable JSON object.

    Entries are stored as a sorted tuple to provide deterministic
    iteration, equality, and hashing.

    The constructor is intentionally private in normal usage.
    Use freeze_json() to normalize external values.
    """

    _items: tuple[tuple[str, "FrozenJson"], ...]

    def __post_init__(self) -> None:
        previous: str | None = None

        for key, value in self._items:
            if not isinstance(key, str):
                raise InvalidJsonValueError(
                    "JSON object keys must be strings."
                )

            if previous is not None and key <= previous:
                raise InvalidJsonValueError(
                    "FrozenObject entries must have unique "
                    "keys in ascending order."
                )

            if not _is_frozen_json(value):
                raise InvalidJsonValueError(
                    "FrozenObject contains a non-normalized value."
                )

            previous = key

    def __getitem__(self, key: str) -> "FrozenJson":
        for candidate, value in self._items:
            if candidate == key:
                return value

        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def items(self) -> tuple[tuple[str, "FrozenJson"], ...]:
        """Return immutable key-value entries."""
        return self._items


JsonScalar: TypeAlias = None | bool | int | float | str

FrozenJson: TypeAlias = (
    JsonScalar
    | tuple["FrozenJson", ...]
    | FrozenObject
)

JsonValue: TypeAlias = (
    JsonScalar
    | list["JsonValue"]
    | tuple["JsonValue", ...]
    | Mapping[str, "JsonValue"]
)


def _is_frozen_json(value: object) -> bool:
    """Return whether a value belongs to the immutable JSON domain."""

    if value is None:
        return True

    if isinstance(value, bool):
        return True

    if isinstance(value, int):
        return True

    if isinstance(value, float):
        return math.isfinite(value)

    if isinstance(value, str):
        return True

    if isinstance(value, tuple):
        return all(_is_frozen_json(item) for item in value)

    if isinstance(value, FrozenObject):
        return True

    return False


def freeze_json(value: object) -> FrozenJson:
    """
    Normalize a Python value into an immutable JSON representation.

    Accepted values:

        None
        bool
        int
        finite float
        str
        list
        tuple
        Mapping with string keys

    Mapping keys are sorted lexicographically.

    Cyclic containers, unsupported objects, non-string mapping
    keys, and non-finite floats are rejected.

    Repeated references to the same non-cyclic object are allowed.
    """

    active: set[int] = set()

    def normalize(current: object) -> FrozenJson:

        if current is None:
            return None

        if isinstance(current, bool):
            return current

        if isinstance(current, int):
            return current

        if isinstance(current, float):
            if not math.isfinite(current):
                raise InvalidJsonValueError(
                    "Non-finite floating-point values are not supported."
                )

            return current

        if isinstance(current, str):
            return current

        if isinstance(current, Mapping):
            identity = id(current)

            if identity in active:
                raise InvalidJsonValueError(
                    "Cyclic mappings are not supported."
                )

            active.add(identity)

            try:
                entries: list[tuple[str, FrozenJson]] = []

                for key, item in current.items():
                    if not isinstance(key, str):
                        raise InvalidJsonValueError(
                            "JSON object keys must be strings."
                        )

                    entries.append((key, normalize(item)))

                entries.sort(key=lambda entry: entry[0])

                return FrozenObject(tuple(entries))

            finally:
                active.remove(identity)

        if isinstance(current, (list, tuple)):
            identity = id(current)

            if identity in active:
                raise InvalidJsonValueError(
                    "Cyclic arrays are not supported."
                )

            active.add(identity)

            try:
                return tuple(normalize(item) for item in current)

            finally:
                active.remove(identity)

        raise InvalidJsonValueError(
            f"Unsupported JSON value type: "
            f"{type(current).__name__}."
        )

    return normalize(value)


def thaw_json(value: FrozenJson) -> JsonValue:
    """
    Convert an immutable JSON representation into ordinary
    Python JSON-compatible containers.

    Returned dictionaries and lists are independent copies.
    """

    if isinstance(value, FrozenObject):
        return {
            key: thaw_json(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return [
            thaw_json(item)
            for item in value
        ]

    if (
        value is None
        or isinstance(value, (bool, int, float, str))
    ):
        return value

    raise InvalidJsonValueError(
        f"Unsupported frozen JSON value type: "
        f"{type(value).__name__}."
    )


def canonical_json(value: object) -> str:
    """
    Produce deterministic JSON serialization.

    Object keys are sorted.
    Separators contain no unnecessary whitespace.
    Unicode characters are preserved.
    Non-finite floats are rejected.
    """

    frozen = freeze_json(value)

    return json.dumps(
        thaw_json(frozen),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def json_fingerprint(value: object) -> str:
    """
    Return the SHA-256 fingerprint of canonical JSON.

    The fingerprint identifies a particular normalized
    representation. It does not establish authenticity,
    ownership, or trust.
    """

    serialized = canonical_json(value)

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


_NAMESPACE_PATTERN = re.compile(
    r"^[a-z][a-z0-9._-]{0,62}$"
)

_IDENTIFIER_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$"
)

_VERSION_PATTERN = re.compile(
    r"^(0|[1-9][0-9]*)\."
    r"(0|[1-9][0-9]*)\."
    r"(0|[1-9][0-9]*)$"
)


@dataclass(frozen=True, slots=True, order=True)
class Identity:
    """
    Namespace-qualified identity.

    An identity consists of:

        namespace
        local identifier

    Its canonical textual representation is:

        namespace:identifier

    Identity equality is structural and deterministic.

    Identity does not establish authorization or ownership.
    """

    namespace: str
    identifier: str

    def __post_init__(self) -> None:

        if not isinstance(self.namespace, str):
            raise InvalidIdentityError(
                "Identity namespace must be a string."
            )

        if not isinstance(self.identifier, str):
            raise InvalidIdentityError(
                "Identity identifier must be a string."
            )

        if not _NAMESPACE_PATTERN.fullmatch(self.namespace):
            raise InvalidIdentityError(
                f"Invalid identity namespace: {self.namespace!r}."
            )

        if not _IDENTIFIER_PATTERN.fullmatch(self.identifier):
            raise InvalidIdentityError(
                f"Invalid identity identifier: "
                f"{self.identifier!r}."
            )

    def __str__(self) -> str:
        return f"{self.namespace}:{self.identifier}"

    @classmethod
    def parse(cls, value: str) -> "Identity":
        """
        Parse a canonical namespace-qualified identity.
        """

        if not isinstance(value, str):
            raise InvalidIdentityError(
                "Identity representation must be a string."
            )

        namespace, separator, identifier = value.partition(":")

        if not separator:
            raise InvalidIdentityError(
                "Identity must contain a namespace separator."
            )

        if ":" in identifier:
            raise InvalidIdentityError(
                "Identity must contain exactly one namespace separator."
            )

        return cls(
            namespace=namespace,
            identifier=identifier,
        )


@dataclass(frozen=True, slots=True, order=True)
class Version:
    """
    Strict semantic version.

    Prerelease and build metadata are intentionally excluded
    from this foundational version representation.
    """

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:

        for name, value in (
            ("major", self.major),
            ("minor", self.minor),
            ("patch", self.patch),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise InvalidVersionError(
                    f"Version {name} must be an integer."
                )

            if value < 0:
                raise InvalidVersionError(
                    f"Version {name} cannot be negative."
                )

    def __str__(self) -> str:
        return (
            f"{self.major}."
            f"{self.minor}."
            f"{self.patch}"
        )

    @classmethod
    def parse(cls, value: str) -> "Version":
        """Parse a strict MAJOR.MINOR.PATCH version."""

        if not isinstance(value, str):
            raise InvalidVersionError(
                "Version representation must be a string."
            )

        match = _VERSION_PATTERN.fullmatch(value)

        if match is None:
            raise InvalidVersionError(
                f"Invalid semantic version: {value!r}."
            )

        return cls(
            major=int(match.group(1)),
            minor=int(match.group(2)),
            patch=int(match.group(3)),
        )


@dataclass(frozen=True, slots=True)
class VersionPair:
    """
    Explicit schema and contract versions.

    Schema version identifies the serialized representation.

    Contract version identifies the behavioral obligations
    expected by the receiving component.

    They are deliberately independent.
    """

    schema_version: Version
    contract_version: Version

    def __post_init__(self) -> None:

        if not isinstance(self.schema_version, Version):
            raise InvalidVersionError(
                "Schema version must be a Version."
            )

        if not isinstance(self.contract_version, Version):
            raise InvalidVersionError(
                "Contract version must be a Version."
            )
