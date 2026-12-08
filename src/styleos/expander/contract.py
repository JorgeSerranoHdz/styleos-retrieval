"""Catalog-agnostic JSON contract and deterministic constraint validator for StyleOS expander."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from styleos.bonsai_expansion import strip_empty_thinking_wrapper
from styleos.retrieval.constraints import QueryConstraints, extract_constraints

GarmentRole = Literal[
    "outerwear",
    "top",
    "bottom",
    "footwear",
    "accessory",
    "full_piece",
    "item",
]


class BudgetConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    min_amount: float | None = Field(default=None, ge=0.0)
    max_amount: float | None = Field(default=None, gt=0.0)
    currency: str = Field(default="EUR", min_length=3, max_length=3)

    @model_validator(mode="after")
    def validate_bounds(self) -> BudgetConstraint:
        if self.min_amount is None and self.max_amount is None:
            raise ValueError("budget requires at least one bound")
        if (
            self.min_amount is not None
            and self.max_amount is not None
            and self.min_amount > self.max_amount
        ):
            raise ValueError("min_amount cannot exceed max_amount")
        return self


class HardConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    budget: BudgetConstraint | None = None
    required_categories: list[str] = Field(default_factory=list, max_length=8)
    excluded_categories: list[str] = Field(default_factory=list, max_length=16)
    color_families: list[str] = Field(default_factory=list, max_length=12)
    required_materials: list[str] = Field(default_factory=list, max_length=8)
    excluded_attributes: list[str] = Field(default_factory=list, max_length=12)


class SearchBranch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    role: GarmentRole
    distinctive: bool
    categories: list[str] = Field(min_length=1, max_length=3)
    description: str = Field(min_length=12, max_length=240)
    materials: list[str] = Field(default_factory=list, max_length=6)
    color_families: list[str] = Field(default_factory=list, max_length=6)


class ExpansionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    interpretation: str = Field(min_length=20, max_length=600)
    hard_constraints: HardConstraints
    searches: list[SearchBranch] = Field(min_length=1, max_length=6)


class ExpanderDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    kind: Literal["plan", "clarify"]
    plan: ExpansionPlan | None = None
    question: str | None = None

    @model_validator(mode="after")
    def validate_envelope(self) -> ExpanderDecision:
        if self.kind == "plan":
            if self.plan is None or self.question is not None:
                raise ValueError("kind='plan' requires plan and forbids question")
        elif self.plan is not None or self.question is None:
            raise ValueError("kind='clarify' requires question and forbids plan")
        else:
            stripped = self.question.strip()
            if not 5 <= len(stripped) <= 350:
                raise ValueError("clarify question must be between 5 and 350 characters")
        return self


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Outcome of schema, taxonomy, and query-constraint preservation checks."""

    valid: bool
    decision: ExpanderDecision | None
    errors: tuple[str, ...]
    constraint_checks: int
    constraints_preserved: int

    @property
    def preservation_rate(self) -> float:
        if self.constraint_checks == 0:
            return 1.0
        return self.constraints_preserved / self.constraint_checks


def _obj_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def build_json_schema(allowed_categories: Sequence[str] | None = None) -> dict[str, Any]:
    """Build strict JSON Schema compatible with llama-server, vLLM, and Responses API."""

    category_item: dict[str, Any] = (
        {"type": "string", "enum": sorted(set(allowed_categories))}
        if allowed_categories
        else {"type": "string", "minLength": 2, "maxLength": 64}
    )
    str_list = {"type": "array", "items": {"type": "string", "minLength": 1}}
    budget_obj = _obj_schema(
        {
            "min_amount": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "max_amount": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "currency": {"type": "string", "minLength": 3, "maxLength": 3},
        }
    )
    hard_obj = _obj_schema(
        {
            "budget": {"anyOf": [budget_obj, {"type": "null"}]},
            "required_categories": {"type": "array", "items": category_item},
            "excluded_categories": {"type": "array", "items": category_item},
            "color_families": str_list,
            "required_materials": str_list,
            "excluded_attributes": str_list,
        }
    )
    branch_obj = _obj_schema(
        {
            "role": {
                "type": "string",
                "enum": [
                    "outerwear",
                    "top",
                    "bottom",
                    "footwear",
                    "accessory",
                    "full_piece",
                    "item",
                ],
            },
            "distinctive": {"type": "boolean"},
            "categories": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": category_item,
            },
            "description": {"type": "string", "minLength": 12, "maxLength": 240},
            "materials": str_list,
            "color_families": str_list,
        }
    )
    plan_obj = _obj_schema(
        {
            "interpretation": {"type": "string", "minLength": 20, "maxLength": 600},
            "hard_constraints": hard_obj,
            "searches": {
                "type": "array",
                "minItems": 1,
                "maxItems": 6,
                "items": branch_obj,
            },
        }
    )
    return _obj_schema(
        {
            "kind": {"type": "string", "enum": ["plan", "clarify"]},
            "plan": {"anyOf": [plan_obj, {"type": "null"}]},
            "question": {
                "anyOf": [
                    {"type": "string", "minLength": 5, "maxLength": 350},
                    {"type": "null"},
                ]
            },
        }
    )


def _check_query_preservation(
    decision: ExpanderDecision,
    parsed_query: QueryConstraints,
    allowed_set: frozenset[str] | None,
) -> tuple[list[str], int, int]:
    errors: list[str] = []
    checks = 0
    preserved = 0
    if decision.kind == "clarify" or decision.plan is None:
        return errors, checks, preserved

    plan = decision.plan
    hc = plan.hard_constraints

    descriptions = [branch.description.strip() for branch in plan.searches]
    if any(not text for text in descriptions):
        errors.append("empty_search_description")
    if len(set(descriptions)) != len(descriptions):
        errors.append("duplicate_search_descriptions")
    if len(plan.searches) >= 2 and not any(branch.distinctive for branch in plan.searches):
        errors.append("missing_distinctive_branch")

    if allowed_set is not None:
        for cat in (*hc.required_categories, *hc.excluded_categories):
            if cat not in allowed_set:
                errors.append(f"invalid_taxonomy_category:{cat}")
        for branch in plan.searches:
            for cat in branch.categories:
                if cat not in allowed_set:
                    errors.append(f"invalid_branch_category:{cat}")

    if parsed_query.price is not None and parsed_query.price.max_eur is not None:
        checks += 1
        if (
            hc.budget is not None
            and hc.budget.max_amount is not None
            and abs(hc.budget.max_amount - parsed_query.price.max_eur) < 1e-6
        ):
            preserved += 1
        else:
            errors.append(f"budget_max_not_preserved:{parsed_query.price.max_eur}")

    if parsed_query.price is not None and parsed_query.price.min_eur is not None:
        checks += 1
        if (
            hc.budget is not None
            and hc.budget.min_amount is not None
            and abs(hc.budget.min_amount - parsed_query.price.min_eur) < 1e-6
        ):
            preserved += 1
        else:
            errors.append(f"budget_min_not_preserved:{parsed_query.price.min_eur}")

    if parsed_query.excluded_types:
        relevant_excluded = (
            set(parsed_query.excluded_types) & allowed_set
            if allowed_set is not None
            else set(parsed_query.excluded_types)
        )
        if relevant_excluded:
            checks += 1
            branch_cats = {cat for branch in plan.searches for cat in branch.categories}
            recorded_excluded = {cat.casefold() for cat in hc.excluded_categories}
            leaked = branch_cats & relevant_excluded
            missing_record = not any(
                cat.casefold() in recorded_excluded for cat in relevant_excluded
            )
            if leaked or missing_record:
                errors.append(
                    f"excluded_category_violation:leaked={sorted(leaked)},missing={missing_record}"
                )
            else:
                preserved += 1

    if parsed_query.excluded_terms or parsed_query.no_prominent_logos:
        checks += 1
        attr_blob = " ".join(hc.excluded_attributes).casefold()
        branch_blob = " ".join(descriptions).casefold()
        terms = list(parsed_query.excluded_terms)
        if parsed_query.no_prominent_logos and "logo" not in terms:
            terms.append("logo")
        term_leaked = [
            t
            for t in terms
            if re.search(rf"\b{re.escape(t)}\b", branch_blob)
            and not re.search(
                rf"\b(?:no|without|non[- ]?)\s+{re.escape(t)}\b", branch_blob
            )
        ]
        if not attr_blob.strip() or term_leaked:
            errors.append(f"excluded_attribute_violation:leaked={term_leaked}")
        else:
            preserved += 1

    if parsed_query.required_materials:
        checks += 1
        plan_materials = {
            m.casefold()
            for m in (*hc.required_materials, *(m for b in plan.searches for m in b.materials))
        }
        plan_text = " ".join(descriptions).casefold()
        all_present = all(
            mat.casefold() in plan_materials or mat.casefold() in plan_text
            for mat in parsed_query.required_materials
        )
        if all_present:
            preserved += 1
        else:
            errors.append(
                f"required_material_missing:{','.join(parsed_query.required_materials)}"
            )

    return errors, checks, preserved


def validate_decision_against_query(
    raw_text: str,
    query: str,
    *,
    allowed_categories: Sequence[str] | None = None,
) -> ValidationReport:
    """Validate raw JSON model output against strict schema, taxonomy, and query constraints."""

    cleaned = strip_empty_thinking_wrapper(raw_text).strip()
    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as error:
        return ValidationReport(
            valid=False,
            decision=None,
            errors=(f"json_decode_error:{error.msg}",),
            constraint_checks=0,
            constraints_preserved=0,
        )

    try:
        decision = ExpanderDecision.model_validate(decoded)
    except ValidationError as error:
        details = tuple(
            f"schema:{'.'.join(str(p) for p in err['loc'])}:{err['msg']}"
            for err in error.errors()
        )
        return ValidationReport(
            valid=False,
            decision=None,
            errors=details,
            constraint_checks=0,
            constraints_preserved=0,
        )

    allowed_set = frozenset(allowed_categories) if allowed_categories else None
    parsed_query = extract_constraints(query)
    errors, checks, preserved = _check_query_preservation(
        decision, parsed_query, allowed_set
    )
    return ValidationReport(
        valid=len(errors) == 0,
        decision=decision,
        errors=tuple(errors),
        constraint_checks=checks,
        constraints_preserved=preserved,
    )
