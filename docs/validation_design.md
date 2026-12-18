# Composing validation with `Validatable`

**Implemented in [common](../packages/common/src/quant_toolkit/common/object/validation.py).** Build and edit low-level terms freely. A product can validate the assembled
instrument once before compilation. A caller can also validate any component independently.

## Severity and category

Severity determines when to raise. An optional domain category identifies the problem.
Each `ValidationMessage` carries a level, message, field path and optional category.

| Call | Raises after collecting all messages |
| --- | --- |
| `leg.validate()` | Failures only, the default `ValidationLevel.Failure` (30) |
| `leg.validate(ValidationLevel.Warning)` | Warnings (20) and failures |
| `leg.validate(ValidationLevel.Assumption)` | Assumptions (10), warnings and failures |
| `leg.validate(None)` | Never. Returns the complete report |

These three levels live in `common`. Domains can define
their own category enums, so two warnings can be filtered independently. Reserve message
subclasses for cases that need extra structured data.

```python
from quant_toolkit.finance.instruments.enums import InstrumentValidationType

report = leg.validate(None)
schedule_issues = report.by_category(InstrumentValidationType.InvalidSchedule)
highest_level = report.max_severity  # None for an empty report
```

## Writing a validator

```python
from dataclasses import dataclass

from quant_toolkit.common.object import Validatable, ValidationResult
from quant_toolkit.finance.instruments.leg import Leg


@dataclass(frozen=True)
class SwapTerms(Validatable):
    pay_leg: Leg
    receive_leg: Leg

    def _validation_components(self) -> dict[str, Leg]:
        return {"pay_leg": self.pay_leg, "receive_leg": self.receive_leg}

    def _validate_impl(self, result: ValidationResult) -> None:
        if self.pay_leg.currency != self.receive_leg.currency:
            result.add_failure("Expected a single-currency swap", path="receive_leg.currency")
```

Define only the hooks a class needs. Omit `super()` in both hooks. The example assumes
both legs are present. Check required fields and types locally when accepting partial input.

## How one call collects the results

1. **Inheritance.** Cache the class-local hooks in reverse method resolution order (MRO).
   Run each once, base first, including the shared base in a diamond.
2. **Composition.** A separate `_validation_components()` hook names children such as
   `pay_leg` and `receive_leg`. Walk declared children and collections with a shared
   `ValidationResult`, preserving paths such as `pay_leg.coupon.events[2].coupon.rate_index`.
   Lists and tuples use indices. Mappings use keys. The walker skips `None` and scalar values,
   reports cycles and checks shared objects at each path.
3. **Local rules.** Each `_validate_impl(result)` contributes its own checks. If the effective
   date is missing, record it and skip comparisons that need it. Still check maturity,
   coupon terms, balances and reset cadence.
4. **Reporting.** Only the outer call applies the threshold. Raise one `ValidationException`
   containing the full report and the messages that met or exceeded the threshold.

## Migration

Replace `validate(raise_on=set())` with `validate(None)`. Previously, explicit `None`
raised on failures. Use `validate()` to retain that behaviour. Replace `ValidationType`
and severity sets with a `ValidationLevel` threshold. Filter the report for individual
levels or categories. `DataConformance` has been retired.

Legacy `_validate_impl(self)` hooks returning a report still follow their cooperative
`super()` chain. Migrate subclasses first. A new-style subclass can extend a legacy base.
