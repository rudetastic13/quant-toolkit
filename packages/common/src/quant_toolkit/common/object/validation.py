"""Collect validation messages across class hierarchies and declared components."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from functools import cache
from inspect import signature
from typing import TYPE_CHECKING


class ValidationLevel(IntEnum):
    """Inclusive severity thresholds, ordered from least to most severe."""

    Assumption = 10
    Warning = 20
    Failure = 30


@dataclass(slots=True, frozen=True)
class ValidationMessage:
    """One finding with a path relative to the root and an optional domain tag."""

    level: ValidationLevel
    message: str
    path: str = ""
    category: Enum | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.level, ValidationLevel):
            raise TypeError("level must be a ValidationLevel")
        if self.category is not None and not isinstance(self.category, Enum):
            raise TypeError("category must be an enum member or None")

    def __str__(self) -> str:
        location = f"{self.path}: " if self.path else ""
        return f"[{self.level.name}] {location}{self.message}"


def _join(prefix: str, path: str) -> str:
    """Join two relative field paths, either of which may be empty."""
    return f"{prefix}.{path}" if prefix and path else prefix or path


@dataclass(slots=True)
class ValidationResult:
    """Ordered findings collected during one validation call.

    The traversal scopes paths on this collector. Rules supply only the field
    path relative to the object they are checking.
    """

    messages: list[ValidationMessage] = field(default_factory=list)
    _path: str = field(default="", init=False, repr=False, compare=False)
    _active: set[int] = field(default_factory=set, init=False, repr=False, compare=False)

    def of_level(self, level: ValidationLevel) -> list[ValidationMessage]:
        """Select exactly one severity level."""
        return [m for m in self.messages if m.level is level]

    def by_category(self, category: Enum | None) -> list[ValidationMessage]:
        """Select one domain's enum member, or unclassified messages for None."""
        return [m for m in self.messages if m.category is category]

    @property
    def failures(self) -> list[ValidationMessage]:
        return self.of_level(ValidationLevel.Failure)

    @property
    def warnings(self) -> list[ValidationMessage]:
        return self.of_level(ValidationLevel.Warning)

    @property
    def assumptions(self) -> list[ValidationMessage]:
        return self.of_level(ValidationLevel.Assumption)

    @property
    def max_severity(self) -> ValidationLevel | None:
        """Highest level present, or None for an empty report."""
        return max((m.level for m in self.messages), default=None)

    def has_at_least(self, level: ValidationLevel) -> bool:
        """Whether any message reaches the given threshold."""
        return any(m.level >= level for m in self.messages)

    @property
    def has_failures(self) -> bool:
        return self.has_at_least(ValidationLevel.Failure)

    @property
    def has_warnings(self) -> bool:
        return any(m.level is ValidationLevel.Warning for m in self.messages)

    def add(self, level: ValidationLevel, message: str, *, path: str = "", category: Enum | None = None) -> None:
        """Append a finding at the current component or one of its fields."""
        self.messages.append(ValidationMessage(level, message, _join(self._path, path), category))

    def add_failure(self, message: str, *, path: str = "", category: Enum | None = None) -> None:
        """Record a condition that prevents use of this object."""
        self.add(ValidationLevel.Failure, message, path=path, category=category)

    def add_warning(self, message: str, *, path: str = "", category: Enum | None = None) -> None:
        """Record a condition that warrants review."""
        self.add(ValidationLevel.Warning, message, path=path, category=category)

    def add_assumption(self, message: str, *, path: str = "", category: Enum | None = None) -> None:
        """Record an assumption made in interpreting the input."""
        self.add(ValidationLevel.Assumption, message, path=path, category=category)

    def validate_child(self, path: str, child: Validatable) -> None:
        """Collect a manually selected child under a relative path without raising."""
        self._visit(child, _join(self._path, path))

    def _visit(self, value: object, path: str) -> None:
        """Follow declared edges only. A shared child is checked at each distinct path."""
        if value is None:
            return
        identity = id(value)
        if identity in self._active:
            self.messages.append(ValidationMessage(ValidationLevel.Failure, "cyclic validation component", path))
            return

        self._active.add(identity)
        previous = self._path
        self._path = path
        try:
            if isinstance(value, Validatable):
                components, rules = _plan(type(value))
                for declare in components:
                    for name, child in declare(value).items():
                        self._visit(child, _join(path, name))
                for rule in rules:
                    rule(value, self)
            elif isinstance(value, (list, tuple)):
                for index, child in enumerate(value):
                    self._visit(child, f"{path}[{index}]")
            elif isinstance(value, Mapping):
                for key, child in value.items():
                    self._visit(child, f"{path}[{key!r}]")
        finally:
            self._path = previous
            self._active.remove(identity)

    def __add__(self, other: ValidationResult) -> ValidationResult:
        return ValidationResult(messages=self.messages + other.messages)

    def __iadd__(self, other: ValidationResult) -> ValidationResult:
        if self._path:
            self.messages.extend([replace(m, path=_join(self._path, m.path)) for m in other.messages])
        else:
            self.messages.extend(other.messages)
        return self

    def __len__(self) -> int:
        return len(self.messages)

    def __bool__(self) -> bool:
        return bool(self.messages)

    def __str__(self) -> str:
        if not self.messages:
            return "ValidationResult: no issues"
        lines = [f"ValidationResult: {len(self.messages)} issue(s)"]
        lines.extend(f"  - {message}" for message in self.messages)
        return "\n".join(lines)


class ValidationException(Exception):
    """The full report and the subset that reached the caller's threshold."""

    def __init__(self, result: ValidationResult, raise_on: ValidationLevel) -> None:
        self.result = result
        self.raise_on = raise_on
        self.triggering_messages = [m for m in result.messages if m.level >= raise_on]
        lines = [f"Validation failed with {len(self.triggering_messages)} issue(s):"]
        lines.extend(f"  - {message}" for message in self.triggering_messages)
        super().__init__("\n".join(lines))


class Validatable:
    """Explicit validation of local rules and named child components.

    Define _validation_components(self) to return a mapping of field names to
    children, sequences or mappings. Local rules check required fields and
    component types. Define _validate_impl(self, result) to append findings.
    The framework calls each class's own hooks in reverse MRO order. Omit
    super() in these hooks.
    """

    def validate(self, raise_on: ValidationLevel | None = ValidationLevel.Failure) -> ValidationResult:
        """Collect all findings, then apply the caller's severity threshold.

        Parameters
        ----------
        raise_on : ValidationLevel or None
            Minimum level that raises. Defaults to Failure. Pass None to
            collect every finding without raising a validation exception.

        Returns
        -------
        ValidationResult
            Complete report, including messages below the threshold.

        Raises
        ------
        ValidationException
            At least one message reached the threshold.
        """
        if raise_on is not None and not isinstance(raise_on, ValidationLevel):
            raise TypeError("raise_on must be a ValidationLevel or None")
        result = ValidationResult()
        result._visit(self, "")
        if raise_on is not None and result.messages and result.has_at_least(raise_on):
            raise ValidationException(result, raise_on)
        return result

    if TYPE_CHECKING:

        def _validate_impl(self, result: ValidationResult) -> None: ...
    else:

        def _validate_impl(self) -> ValidationResult:
            """Terminate legacy cooperative hooks that return their own report."""
            return ValidationResult()


type _Components = Callable[[Validatable], Mapping[str, object]]
type _Rule = Callable[[Validatable, ValidationResult], None]


@cache
def _plan(cls: type[Validatable]) -> tuple[tuple[_Components, ...], tuple[_Rule, ...]]:
    """Resolve class-local hooks once without retaining instances or component values."""
    components: list[_Components] = []
    rules: list[_Rule] = []
    legacy = None
    for base in reversed(cls.__mro__):
        if base is Validatable:
            continue
        if declare := vars(base).get("_validation_components"):
            components.append(declare)
        rule = vars(base).get("_validate_impl")
        if rule is None:
            continue
        params = signature(rule).parameters
        if len(params) == 1:
            # Only the most-derived legacy override runs. Its super() calls
            # already visit the rest of the cooperative chain.
            if rules:
                raise TypeError(f"{base.__name__} must use _validate_impl(self, result) above a migrated base")
            legacy = rule
        elif len(params) == 2:
            rules.append(rule)
        else:
            raise TypeError(f"{base.__name__} must define _validate_impl(self, result)")

    if legacy is not None:

        def collect_legacy(value: Validatable, result: ValidationResult) -> None:
            result += legacy(value)

        rules.insert(0, collect_legacy)
    return tuple(components), tuple(rules)
