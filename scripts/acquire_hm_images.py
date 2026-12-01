"""Acquire validated main images for a local canonical H&M catalogue."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.catalog.acquisition import HmImageAcquirer
    from styleos.catalog.contracts import CanonicalProduct

    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    lines = args.catalog.read_text(encoding="utf-8").splitlines()
    if args.limit is not None:
        lines = lines[: args.limit]
    products = tuple(CanonicalProduct(**json.loads(line)) for line in lines)
    outcomes = HmImageAcquirer(args.image_dir).acquire_many(products, workers=args.workers)
    counts = Counter(outcome.status for outcome in outcomes)
    payload = {"counts": dict(sorted(counts.items())), "outcomes": [asdict(item) for item in outcomes]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".incomplete")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(payload["counts"], sort_keys=True))
    return 0 if counts["success"] else 2


if __name__ == "__main__":
    raise SystemExit(_main())
