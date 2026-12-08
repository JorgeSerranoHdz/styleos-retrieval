"""Catalog-agnostic query expansion and hard-constraint contract package."""

from styleos.expander.contract import (
    BudgetConstraint,
    ExpanderDecision,
    ExpansionPlan,
    HardConstraints,
    SearchBranch,
    ValidationReport,
    build_json_schema,
    validate_decision_against_query,
)
from styleos.expander.prompts import EXPANDER_SYSTEM_PROMPT, format_user_message
from styleos.expander.synthetic_data import (
    GENERAL_ECOMMERCE_CATEGORIES,
    HM_MENSWEAR_CATEGORIES,
    SeedQuery,
    filter_leakage,
    generate_seed_queries,
    normalize_for_dedup,
    simulate_teacher_response,
)

__all__ = [
    "EXPANDER_SYSTEM_PROMPT",
    "GENERAL_ECOMMERCE_CATEGORIES",
    "HM_MENSWEAR_CATEGORIES",
    "BudgetConstraint",
    "ExpanderDecision",
    "ExpansionPlan",
    "HardConstraints",
    "SearchBranch",
    "SeedQuery",
    "ValidationReport",
    "build_json_schema",
    "filter_leakage",
    "format_user_message",
    "generate_seed_queries",
    "normalize_for_dedup",
    "simulate_teacher_response",
    "validate_decision_against_query",
]
