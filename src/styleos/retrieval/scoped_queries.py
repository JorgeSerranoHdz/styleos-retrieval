"""One-call query compilation with an externally auditable scope assessment."""

import json

from pydantic import BaseModel, ConfigDict, Field

from styleos.retrieval.evidence_queries import (
    PROMPT as QUERY_PROMPT,
)
from styleos.retrieval.evidence_queries import (
    EvidenceQuery,
    evidence_packet,
    validate_queries,
)

PROMPT = """First report the requested scope and the scope of the actual clothing
information in the evidence. These are brief factual summaries, not reasoning.
requested_scope states the requested identity, period and role. source_scope states
whose clothes are described, when they were worn and in what context; state unknown
when the source does not establish it. usable is true only if the actual garment
information supports the requested scope. Historical background about a person's
career does not establish the period of a different outfit described in that source.
Then compile queries only when usable. Return JSON with assessment containing
requested_scope, source_scope, usable, followed by queries.\n""" + QUERY_PROMPT.replace(
    'Return only JSON: {"queries": []} when evidence is insufficient; otherwise up to',
    "Return queries: [] when evidence is insufficient; otherwise up to",
)


class ScopeAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    requested_scope: str = Field(min_length=1, max_length=300)
    source_scope: str = Field(min_length=1, max_length=500)
    usable: bool


class ScopedQueries(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    assessment: ScopeAssessment
    queries: list[EvidenceQuery] = Field(max_length=6)


def compile_scoped(query, passages, generate):
    evidence = evidence_packet(passages)
    if not evidence:
        return {"raw": None, "assessment": None, "queries": [], "evidence": []}
    schema = ScopedQueries.model_json_schema()
    schema["$defs"]["EvidenceQuery"]["properties"]["evidence_ids"]["items"]["enum"] = [
        p["id"] for p in evidence
    ]
    raw = generate(
        json.dumps({"request": query, "evidence": evidence}, ensure_ascii=False),
        system=PROMPT,
        response_format={"type": "json_object", "schema": schema},
    )
    parsed = ScopedQueries.model_validate_json(raw)
    if not parsed.assessment.usable and parsed.queries:
        raise ValueError("queries contradict unusable source scope")
    validated = validate_queries(
        json.dumps({"queries": [q.model_dump() for q in parsed.queries]}), evidence
    )
    return {
        "raw": raw,
        "assessment": parsed.assessment.model_dump(),
        "queries": validated,
        "evidence": evidence,
    }
