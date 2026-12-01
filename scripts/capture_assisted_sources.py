"""Capture the first two recorded search hits for an assisted evidence replay."""

import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from styleos.retrieval.cultural_sources import ArticleText, excerpts, fetch

base = Path(sys.argv[1])
inputs = json.loads((base / "search-hits.json").read_text())
start = time.monotonic()
deadline = start + 20
passages = []
events = []
for index, hit in enumerate(inputs["hits"][:2]):
    event = dict(hit)
    try:
        body, headers = fetch(hit["url"], deadline)
        if headers.get_content_type() != "text/html":
            raise ValueError("non-HTML source")
        parser = ArticleText()
        parser.feed(
            body.decode(headers.get_content_charset() or "utf-8", errors="replace")
        )
        for number, text in enumerate(excerpts("".join(parser.parts))):
            passages.append(
                {
                    "id": f"assisted-{index}-{number}",
                    "text": text,
                    "title": hit["title"],
                    "url": hit["url"],
                    "published": None,
                    "retrieved": datetime.now(UTC).isoformat(),
                    "sha256": hashlib.sha256(body).hexdigest(),
                }
            )
    except (ValueError, OSError, TimeoutError) as error:
        event["error"] = str(error)
    events.append(event)
capture = {
    "search": inputs["search"],
    "passages": passages,
    "acquisition": "assisted-chat-search",
    "search_seconds": inputs["seconds"],
    "read_seconds": time.monotonic() - start,
    "events": events,
}
(base / "assisted-capture.json").write_text(
    json.dumps(capture, ensure_ascii=False, indent=2)
)
print(base.name, len(passages), [(e["url"], e.get("error")) for e in events])
