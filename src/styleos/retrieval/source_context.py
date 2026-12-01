"""Preserve explicit publication datelines and document endings during extraction."""

import hashlib
import json
import re
import time
from datetime import UTC, datetime

from styleos.retrieval.cultural_sources import fetch, public_url


def publication_date(text, hint=None):
    candidates = []
    for match in re.finditer(
        r"(?im)^\s*(?:published(?:\s+time)?|publication\s+date)\s*:\s*([^\n]+)", text
    ):
        value = match[1].strip()
        parsed = None
        for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
            try:
                parsed = (
                    datetime.strptime(value, fmt).replace(tzinfo=UTC).date().isoformat()
                )
                break
            except ValueError:
                pass
        if parsed:
            candidates.append({"date": parsed, "quote": match[0].strip()})
    unique = {row["date"] for row in candidates}
    if len(unique) == 1:
        return {
            "published": candidates[0]["date"],
            "date_evidence": candidates[0]["quote"],
            "method": "explicit_dateline",
        }
    if not candidates and hint:
        try:
            parsed = datetime.fromisoformat(str(hint)).date().isoformat()
            return {
                "published": parsed,
                "date_evidence": str(hint),
                "method": "provider_metadata",
            }
        except ValueError:
            pass
    return {
        "published": None,
        "date_evidence": None,
        "method": "ambiguous" if candidates else "absent",
    }


def readable_document(url, deadline=None):
    public_url(url)
    body, _ = fetch(
        "https://r.jina.ai/" + url,
        deadline or time.monotonic() + 20,
        {"Accept": "application/json", "X-Timeout": "8", "X-Retain-Images": "none"},
    )
    raw = json.loads(body)
    page = raw.get("data", {})
    if int(page.get("httpStatus") or 200) >= 400 or not page.get("content"):
        raise ValueError("readable source unavailable")
    content = page["content"]
    context = {
        "url": url,
        "title": page.get("title"),
        **publication_date(content, page.get("publishedTime")),
        "ending": content[-1000:],
        "provider": "Jina Reader",
        "body_sha256": hashlib.sha256(body).hexdigest(),
    }
    return context, raw
