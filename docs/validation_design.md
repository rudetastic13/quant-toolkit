# Composing validation with `Validatable`

**Proposed API.** Build and edit low-level terms freely. A product can validate the assembled
instrument once before compilation. A caller can also validate any component independently.

## Severity and category

Severity determines when to raise. An optional domain category identifies the problem.
Each `ValidationMessage` carries a level, message, field path and optional category.

| Proposed call | Raises after collecting all messages |
| --- | --- |
| `swap.validate()` | Failures only, the default `ValidationLevel.Failure` (30) |
| `swap.validate(ValidationLevel.Warning)` | Warnings (20) and failures |
| `swap.validate(ValidationLevel.Assumption)` | Assumptions (10), warnings and failures |
| `swap.validate(None)` | Never. Returns the complete report |

Keep these three levels in `common`. Retire `DataConformance` as a severity. Domains can define
their own category enums, so two warnings can be filtered independently. Reserve message
subclasses for cases that need extra structured data.

```python
report = swap.validate(None)
schedule_issues = report.by_category(InstrumentValidationType.InvalidSchedule)
```

## How one call collects the results

1. **Inheritance.** Cache the class-local hooks in reverse method resolution order (MRO).
   Run each once, base first, including the shared base in a diamond.
2. **Composition.** A separate `_validation_components()` hook names children such as
   `pay_leg` and `receive_leg`. Walk declared children and collections with a shared
   `ValidationResult`, preserving paths such as `pay_leg.coupon.events[2].coupon.rate_index`.
3. **Local rules.** Each `_validate_impl(result)` contributes its own checks. If the effective
   date is missing, record it and skip comparisons that need it. Still check maturity,
   coupon terms, balances and reset cadence.
4. **Reporting.** Only the outer call applies the threshold. Raise one `ValidationException`
   containing the full report and the messages that met or exceeded the threshold.

## Migration

The [current implementation](../packages/common/src/quant_toolkit/common/object/validation.py)
uses `validate_child()` and cooperative `super()` calls. Today `validate(None)` raises on
failures and `validate(raise_on=set())` collects only. Audit both forms before changing the
default argument. Keep legacy hooks on their existing call path until migrated so the MRO
walk cannot run a base rule twice.
