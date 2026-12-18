from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from unittest.mock import patch

from quant_toolkit.common.object import (
    CommonObject,
    Validatable,
    ValidationException,
    ValidationMessage,
    ValidationResult,
    ValidationLevel,
)
from quant_toolkit.common.object.serializer import Serializable
from quant_toolkit.common.testing import UnitTest


class TestValidationMessage(UnitTest):
    def test_str_format(self):
        msg = ValidationMessage(ValidationLevel.Failure, "bad value")
        self.assertEqual(str(msg), "[Failure] bad value")

    def test_frozen(self):
        msg = ValidationMessage(ValidationLevel.Warning, "warn")
        with self.assertRaises(AttributeError):
            msg.message = "other"


class TestValidationResult(UnitTest):
    def test_empty_result(self):
        result = ValidationResult()
        self.assertEqual(len(result), 0)
        self.assertFalse(result)
        self.assertFalse(result.has_failures)
        self.assertFalse(result.has_warnings)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.warnings, [])

    def test_add_failure(self):
        result = ValidationResult()
        result.add_failure("something broke")
        self.assertEqual(len(result), 1)
        self.assertTrue(result)
        self.assertTrue(result.has_failures)
        self.assertEqual(result.failures[0].message, "something broke")

    def test_add_warning(self):
        result = ValidationResult()
        result.add_warning("heads up")
        self.assertTrue(result.has_warnings)
        self.assertFalse(result.has_failures)
        self.assertEqual(result.warnings[0].message, "heads up")

    def test_add_assumption(self):
        result = ValidationResult()
        result.add_assumption("assuming 30/360")
        self.assertEqual(result.assumptions[0].message, "assuming 30/360")

    def test_category_is_independent_of_severity_and_enum_domain(self):
        class ContractIssue(StrEnum):
            Missing = "missing"

        class MarketIssue(StrEnum):
            Missing = "missing"

        result = ValidationResult()
        self.assertIsNone(result.max_severity)
        result.add_warning("defaulted", category=ContractIssue.Missing)
        result.add_warning("optional", category=MarketIssue.Missing)
        result.add_failure("required", category=ContractIssue.Missing)
        result.add_assumption("uncategorized")
        self.assertEqual(result.by_category(ContractIssue.Missing), [result.messages[0], result.messages[2]])
        self.assertEqual(result.by_category(None), result.assumptions)
        self.assertIs(result.max_severity, ValidationLevel.Failure)
        self.assertTrue(result.has_at_least(ValidationLevel.Warning))

    def test_level_and_category_must_be_typed(self):
        with self.assertRaises(TypeError):
            ValidationMessage(20, "bad")
        with self.assertRaises(TypeError):
            ValidationResult().add_warning("bad", category="untyped")

    def test_of_level_filters_correctly(self):
        result = ValidationResult()
        result.add_failure("fail")
        result.add_warning("warn")
        result.add_failure("fail2")
        self.assertEqual(len(result.of_level(ValidationLevel.Failure)), 2)
        self.assertEqual(len(result.of_level(ValidationLevel.Warning)), 1)
        self.assertEqual(len(result.of_level(ValidationLevel.Assumption)), 0)

    def test_add_combines_results(self):
        r1 = ValidationResult()
        r1.add_failure("f1")
        r2 = ValidationResult()
        r2.add_warning("w1")
        combined = r1 + r2
        self.assertEqual(len(combined), 2)
        self.assertTrue(combined.has_failures)
        self.assertTrue(combined.has_warnings)
        # originals unchanged
        self.assertEqual(len(r1), 1)
        self.assertEqual(len(r2), 1)

    def test_iadd_extends_in_place(self):
        r1 = ValidationResult()
        r1.add_failure("f1")
        r2 = ValidationResult()
        r2.add_warning("w1")
        r1 += r2
        self.assertEqual(len(r1), 2)

    def test_str_empty(self):
        result = ValidationResult()
        self.assertIn("no issues", str(result))

    def test_str_with_messages(self):
        result = ValidationResult()
        result.add_failure("bad")
        s = str(result)
        self.assertIn("1 issue(s)", s)
        self.assertIn("[Failure] bad", s)


class TestValidationException(UnitTest):
    def test_exception_message_format(self):
        result = ValidationResult()
        result.add_failure("f1")
        result.add_failure("f2")
        exc = ValidationException(result, ValidationLevel.Failure)
        self.assertIn("2 issue(s)", str(exc))
        self.assertIn("[Failure] f1", str(exc))

    def test_exception_preserves_full_result(self):
        result = ValidationResult()
        result.add_failure("fail")
        result.add_warning("warn")
        exc = ValidationException(result, ValidationLevel.Failure)
        self.assertEqual(len(exc.result.messages), 2)
        self.assertEqual(len(exc.triggering_messages), 1)

    def test_exception_filters_triggering_messages(self):
        result = ValidationResult()
        result.add_failure("fail")
        result.add_warning("warn")
        result.add_assumption("assume")
        exc = ValidationException(result, ValidationLevel.Warning)
        self.assertEqual(len(exc.triggering_messages), 2)
        types = {m.level for m in exc.triggering_messages}
        self.assertEqual(types, {ValidationLevel.Warning, ValidationLevel.Failure})


class TestCommonObject(UnitTest):
    def test_is_validatable_instance(self):
        obj = CommonObject()
        self.assertIsInstance(obj, Validatable)

    def test_is_serializable_instance(self):
        obj = CommonObject()
        self.assertIsInstance(obj, Serializable)

    def test_validate_empty_passes(self):
        obj = CommonObject()
        result = obj.validate()
        self.assertFalse(result)

    def test_threshold_applies_only_after_all_components_and_local_rules(self):
        class Child(CommonObject):
            def _validate_impl(self, result: ValidationResult) -> None:
                result.add_warning("review", path="quantity")
                result.add_failure("missing")

        class Parent(CommonObject):
            def _validation_components(self):
                return {"terms": Child()}

            def _validate_impl(self, result: ValidationResult) -> None:
                result.add_assumption("defaulted")

        parent = Parent()
        report = parent.validate(None)
        self.assertEqual([m.path for m in report.messages], ["terms.quantity", "terms", ""])
        for level, expected in (
            (ValidationLevel.Failure, report.failures),
            (ValidationLevel.Warning, report.messages[:2]),
            (ValidationLevel.Assumption, report.messages),
        ):
            with self.subTest(level=level), self.assertRaises(ValidationException) as exc:
                parent.validate(level)
            self.assertEqual(exc.exception.triggering_messages, expected)
            self.assertEqual(exc.exception.result, report)
            self.assertIs(exc.exception.raise_on, level)
        with self.assertRaisesRegex(ValidationException, "terms: missing") as exc:
            parent.validate()
        self.assertEqual(exc.exception.triggering_messages, report.failures)

    def test_reject_invalid_thresholds_even_when_clean(self):
        for invalid in (set(), 10, "Warning"):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                CommonObject().validate(invalid)

    def test_reverse_mro_walk_is_cached_and_diamond_rules_run_once(self):
        calls = []

        class Root(Validatable):
            def _validate_impl(self, result):
                calls.append("root")

        class Left(Root):
            def _validate_impl(self, result):
                calls.append("left")

        class Right(Root):
            def _validate_impl(self, result):
                calls.append("right")

        class Diamond(Left, Right):
            def _validate_impl(self, result):
                calls.append("diamond")

        Diamond().validate()
        with patch("quant_toolkit.common.object.validation.signature", side_effect=AssertionError("uncached plan")):
            Diamond().validate()
        self.assertEqual(calls, ["root", "right", "left", "diamond"] * 2)

    def test_nested_collections_shared_children_and_inherited_declarations(self):
        collectors = []

        @dataclass
        class Item(Validatable):
            value: str

            def _validate_impl(self, result):
                collectors.append(result)
                result.add_warning(self.value, path="value")

        @dataclass
        class Base(Validatable):
            item: Item

            def _validation_components(self):
                return {"left": self.item}

        class Pair(Base):
            def _validation_components(self):
                return {"books": {"USD": [(self.item, None)]}}

            def _validate_impl(self, result):
                collectors.append(result)
                result.add_warning("root")

        for name in ("one", "two"):
            collectors.clear()
            report = Pair(Item(name)).validate()
            self.assertEqual([m.path for m in report.messages], ["left.value", "books['USD'][0][0].value", ""])
            self.assertEqual([m.message for m in report.messages], [name, name, "root"])
            self.assertTrue(all(collector is report for collector in collectors))

    def test_cycles_do_not_hide_sibling_findings(self):
        class Container(Validatable):
            def _validation_components(self):
                children = [self]
                children.append(children)
                return {"children": children}

            def _validate_impl(self, result):
                result.add_failure("independent")

        report = Container().validate(None)
        self.assertEqual([m.path for m in report.failures], ["children[0]", "children[1]", ""])

    def test_legacy_cooperative_base_can_supply_findings_to_a_migrated_subclass(self):
        class Base(CommonObject):
            def _validate_impl(self):
                result = super()._validate_impl()
                result.add_warning("base")
                return result

        class Middle(Base):
            def _validate_impl(self):
                result = super()._validate_impl()
                result.add_warning("middle", path="price")
                return result

        class Derived(Middle):
            def _validate_impl(self, result):
                result.add_warning("derived")

        report = ValidationResult()
        report.validate_child("item", Derived())
        self.assertEqual([m.path for m in report.messages], ["item", "item.price", "item"])
        self.assertEqual([m.message for m in report.messages], ["base", "middle", "derived"])

    def test_validate_raises_on_failure(self):
        @dataclass
        class Broken(CommonObject):
            def _validate_impl(self) -> ValidationResult:
                result = super()._validate_impl()
                result.add_failure("broken")
                return result

        with self.assertRaises(ValidationException) as ctx:
            Broken().validate()
        self.assertEqual(len(ctx.exception.triggering_messages), 1)

    def test_validate_does_not_raise_on_warning_by_default(self):
        @dataclass
        class Warned(CommonObject):
            def _validate_impl(self) -> ValidationResult:
                result = super()._validate_impl()
                result.add_warning("just a warning")
                return result

        result = Warned().validate()
        self.assertTrue(result.has_warnings)

    def test_assumption_threshold(self):
        @dataclass
        class Assumed(CommonObject):
            def _validate_impl(self) -> ValidationResult:
                result = super()._validate_impl()
                result.add_assumption("assumed something")
                return result

        with self.assertRaises(ValidationException):
            Assumed().validate(raise_on=ValidationLevel.Assumption)

    def test_validate_none_never_raises(self):
        @dataclass
        class Broken(CommonObject):
            def _validate_impl(self) -> ValidationResult:
                result = super()._validate_impl()
                result.add_failure("broken")
                return result

        result = Broken().validate(raise_on=None)
        self.assertTrue(result.has_failures)

    def test_legacy_subclass_validation_chain(self):
        @dataclass(kw_only=True)
        class Parent(CommonObject):
            name: str = ""

            def _validate_impl(self) -> ValidationResult:
                result = super()._validate_impl()
                if not self.name:
                    result.add_failure("name is required")
                return result

        @dataclass(kw_only=True)
        class Child(Parent):
            value: float = 0.0

            def _validate_impl(self) -> ValidationResult:
                result = super()._validate_impl()
                if self.value < 0:
                    result.add_warning("value is negative")
                return result

        # Both validations fire
        child = Child(name="", value=-1.0)
        with self.assertRaises(ValidationException):
            child.validate()

        # Only warning, no raise with default raise_on
        child2 = Child(name="ok", value=-1.0)
        result = child2.validate()
        self.assertTrue(result.has_warnings)
        self.assertFalse(result.has_failures)

        # Clean
        child3 = Child(name="ok", value=1.0)
        result = child3.validate()
        self.assertFalse(result)
