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
    description: str = Field(min_length=12, max_length=180)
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
                raise ValueError(
                    "clarify question must be between 5 and 350 characters"
                )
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
        if self.decision is None:
            return 0.0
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


def build_json_schema(
    allowed_categories: Sequence[str] | None = None,
) -> dict[str, Any]:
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
            "required_categories": {
                "type": "array",
                "items": category_item,
                "maxItems": 8,
            },
            "excluded_categories": {
                "type": "array",
                "items": category_item,
                "maxItems": 16,
            },
            "color_families": {**str_list, "maxItems": 12},
            "required_materials": {**str_list, "maxItems": 8},
            "excluded_attributes": {**str_list, "maxItems": 12},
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
            "description": {"type": "string", "minLength": 12, "maxLength": 180},
            "materials": {**str_list, "maxItems": 6},
            "color_families": {**str_list, "maxItems": 6},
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


def _category_roots(category: str) -> frozenset[str]:
    """Normalize English plurals and slash-delimited catalog category variants."""

    return frozenset(
        word.rstrip("s") for word in re.findall(r"\w+", category.casefold())
    )


def _free_form_category_matches(category: str, excluded: str) -> bool:
    category_roots = _category_roots(category)
    excluded_roots = _category_roots(excluded)
    headwear = {"hat", "cap", "beanie"}
    if category_roots & headwear and excluded_roots & headwear:
        return True
    return bool(category_roots and excluded_roots) and (
        category_roots <= excluded_roots or excluded_roots <= category_roots
    )


_NEGATIVE_CLAUSE = re.compile(r"\b(?:no\s+|without\s+|non[- ]\s*)[a-z]+", re.IGNORECASE)
_NEGATIVE_SCOPE = re.compile(
    r"\b(?:no\s+|without\s+|non[- ]\s*)[^.,;!?\n]+", re.IGNORECASE
)
_HAT_CATEGORIES = frozenset(
    {
        "Hat",
        "Hat/beanie",
        "Beanie",
        "Cap",
        "Cap/peaked",
        "Hat/brim",
        "Bucket hat",
        "Felt hat",
        "Straw hat",
    }
)


def _text_contains(text: str, term: str) -> bool:
    """Match an explicitly named term, including simple English plurals."""

    return bool(re.search(rf"\b{re.escape(term.strip())}s?\b", text, re.IGNORECASE))


def _positive_text_contains(text: str, term: str) -> bool:
    """Match a whole term only outside English negative clauses."""

    return _text_contains(_NEGATIVE_SCOPE.sub(" ", text), term)


def _excluded_category_groups(categories: Sequence[str]) -> list[frozenset[str]]:
    """Keep distinct garment concepts, collapsing taxonomy aliases such as hats."""

    groups: set[frozenset[str]] = set()
    for category in categories:
        if category in _HAT_CATEGORIES:
            groups.add(_HAT_CATEGORIES)
        elif category in {"Boots", "Bootie"}:
            groups.add(frozenset({"Boots", "Bootie"}))
        else:
            groups.add(frozenset({category}))
    return sorted(groups, key=lambda group: sorted(group))


def _excluded_attribute_groups(parsed: QueryConstraints) -> list[frozenset[str]]:
    """Require explicit coverage of each excluded attribute concept."""

    terms = set(parsed.excluded_terms)
    groups: list[frozenset[str]] = []
    if parsed.no_prominent_logos:
        groups.append(frozenset({"logo"}))
        terms -= {"logo", "print"}
    for aliases in ({"logo", "print"}, {"jeans", "denim"}, {"football", "team"}):
        if terms & aliases:
            groups.append(frozenset(aliases))
            terms -= aliases
    groups.extend(frozenset({term}) for term in sorted(terms))
    return groups


def _role_category_compatible(role: str, category: str) -> bool:
    groups = (
        (
            {
                "Sneakers",
                "Boots",
                "Bootie",
                "Loafers",
                "Sandals",
                "Flat shoe",
                "Flat shoes",
                "Flip flop",
                "Slippers",
                "Other shoe",
            },
            {"footwear", "item"},
        ),
        (
            {
                "Trousers",
                "Chinos",
                "Jeans",
                "Shorts",
                "Swimwear bottom",
                "Pyjama bottom",
            },
            {"bottom", "item"},
        ),
        (
            {"Dungarees"},
            {"bottom", "full_piece", "item"},
        ),
        (
            {"Garment Set", "Jumpsuit/Playsuit", "Pyjama set", "Costumes"},
            {"full_piece", "item"},
        ),
    )
    for categories, roles in groups:
        if any(category.strip().casefold() == c.casefold() for c in categories):
            return role in roles
    outerwear = {
        "Jacket",
        "Coat",
        "Blazer",
        "Overshirt",
        "Tailored Waistcoat",
        "Outdoor Waistcoat",
    }
    return not (
        any(category.strip().casefold() == c.casefold() for c in outerwear)
        and role in {"bottom", "footwear"}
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

    for cat in (
        *hc.required_categories,
        *hc.excluded_categories,
        *(cat for branch in plan.searches for cat in branch.categories),
    ):
        if cat.strip().casefold() in {"open", "any", "all", "none", "n/a", "free-form"}:
            errors.append(f"invalid_placeholder_category:{cat}")

    list_values = (
        *hc.required_categories,
        *hc.excluded_categories,
        *hc.color_families,
        *hc.required_materials,
        *hc.excluded_attributes,
        *(
            value
            for branch in plan.searches
            for value in (*branch.categories, *branch.materials, *branch.color_families)
        ),
    )
    if any(not value.strip() for value in list_values):
        errors.append("empty_list_value")
    if any(
        _free_form_category_matches(required, excluded)
        for required in hc.required_categories
        for excluded in hc.excluded_categories
    ):
        errors.append("conflicting_required_excluded_categories")
    for branch in plan.searches:
        normalized_categories = [c.strip().casefold() for c in branch.categories]
        if len(set(normalized_categories)) != len(normalized_categories):
            errors.append("duplicate_branch_categories")
        if any(
            _NEGATIVE_CLAUSE.search(text)
            for text in (branch.description, *branch.materials)
        ):
            errors.append("negative_clause_in_description")
        for category in branch.categories:
            if not _role_category_compatible(branch.role, category):
                errors.append(f"incompatible_role_category:{branch.role}:{category}")

    descriptions = [branch.description.strip() for branch in plan.searches]
    if any(not text for text in descriptions):
        errors.append("empty_search_description")
    if len(set(descriptions)) != len(descriptions):
        errors.append("duplicate_search_descriptions")
    if len(plan.searches) >= 2 and not any(
        branch.distinctive for branch in plan.searches
    ):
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

    if parsed_query.price is not None:
        checks += 1
        if (
            hc.budget is not None
            and hc.budget.currency.upper() == parsed_query.price.currency.upper()
        ):
            preserved += 1
        else:
            errors.append(
                f"budget_currency_not_preserved:{parsed_query.price.currency}"
            )

    if parsed_query.excluded_types:
        relevant_excluded = (
            set(parsed_query.excluded_types) & allowed_set
            if allowed_set is not None
            else set(parsed_query.excluded_types)
        )
        if relevant_excluded:
            checks += 1

            def matches(category: str, expected: str) -> bool:
                return (
                    _free_form_category_matches(category, expected)
                    if allowed_set is None
                    else category == expected
                )

            leaked = {
                cat
                for branch in plan.searches
                for cat in branch.categories
                if any(matches(cat, excluded) for excluded in relevant_excluded)
            }
            headwear_leaked = allowed_set is None and any(
                _category_roots(excluded) & {"hat", "cap", "beanie"}
                for excluded in relevant_excluded
            ) and any(
                _text_contains(text, term)
                for branch in plan.searches
                for text in (branch.description, *branch.materials)
                for term in ("hat", "cap", "beanie")
            )
            missing_record = any(
                not any(
                    matches(recorded, expected)
                    for recorded in hc.excluded_categories
                    for expected in group
                    if allowed_set is None or expected in allowed_set
                )
                for group in _excluded_category_groups(sorted(relevant_excluded))
            )
            if leaked or missing_record or headwear_leaked:
                errors.append(
                    f"excluded_category_violation:leaked={sorted(leaked)},missing={missing_record},headwear_leaked={headwear_leaked}"
                )
            else:
                preserved += 1

    branch_texts = [
        text for b in plan.searches for text in (b.description, *b.materials)
    ]
    if parsed_query.excluded_terms or parsed_query.no_prominent_logos:
        checks += 1
        groups = _excluded_attribute_groups(parsed_query)
        missing = [
            sorted(group)
            for group in groups
            if not any(
                _text_contains(attr, term)
                for attr in hc.excluded_attributes
                for term in group
            )
            and not (
                group == frozenset({"jeans", "denim"})
                and (allowed_set is None or "Jeans" in allowed_set)
                and any(
                    category.strip().casefold() in {"jeans", "denim"}
                    for category in hc.excluded_categories
                )
            )
        ]
        term_leaked = sorted(
            {
                term
                for group in groups
                for term in group
                if any(
                    _text_contains(text, term)
                    for text in (
                        *branch_texts,
                        *(cat for b in plan.searches for cat in b.categories),
                    )
                )
            }
        )
        if missing or term_leaked:
            errors.append(
                f"excluded_attribute_violation:leaked={term_leaked},missing={missing}"
            )
        else:
            preserved += 1

    if parsed_query.required_materials:
        checks += 1
        all_present = all(
            any(
                _positive_text_contains(text, material)
                for text in (*hc.required_materials, *branch_texts)
            )
            for material in parsed_query.required_materials
        )
        if all_present:
            preserved += 1
        else:
            errors.append(
                f"required_material_missing:{','.join(parsed_query.required_materials)}"
            )

    if parsed_query.required_colors:
        checks += 1
        color_roots = {
            root
            for color in parsed_query.required_colors
            for root in color.casefold().split()
            if root not in {"dark", "light", "off", "yellowish", "greyish", "other"}
        }
        if "blue" in color_roots:
            color_roots.add("navy")
        if "grey" in color_roots:
            color_roots.add("gray")
        color_texts = [
            *hc.color_families,
            *(color for b in plan.searches for color in b.color_families),
            *descriptions,
        ]
        if any(
            _positive_text_contains(text, root)
            for text in color_texts
            for root in color_roots
        ):
            preserved += 1
        else:
            errors.append("required_color_missing")

    relevant_required = [
        cat
        for cat in parsed_query.required_types
        if allowed_set is None or cat in allowed_set
    ]
    if relevant_required:
        checks += 1
        if any(
            (
                _free_form_category_matches(cat, requested)
                if allowed_set is None
                else cat == requested
            )
            for b in plan.searches
            for cat in b.categories
            for requested in relevant_required
        ):
            preserved += 1
        else:
            errors.append("required_category_missing")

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
