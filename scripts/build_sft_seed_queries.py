"""Generate balanced, leakage-free bilingual seed queries for expander SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.synthetic_data import generate_seed_queries, normalize_for_dedup

DEFAULT_BENCHMARK = ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"
DEFAULT_M1_CASES = ROOT / "configs/evaluation/studies/vinted-m1-eval-cases.json"
DEFAULT_OUT = ROOT / "data/derived/expander-v1/seeds"


def load_forbidden_queries(paths: tuple[Path, ...]) -> tuple[str, ...]:
    queries: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.get("cases", ()):
            if isinstance(row, dict) and isinstance(row.get("query"), str):
                queries.append(row["query"])
    return tuple(queries)


def build_seeds(
    *,
    output_dir: Path,
    count: int = 600,
    seed: int = 42,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    m1_path: Path = DEFAULT_M1_CASES,
) -> dict[str, object]:
    forbidden = load_forbidden_queries((benchmark_path, m1_path))
    seeds = generate_seed_queries(count=count, seed=seed, forbidden_queries=forbidden)

    forbidden_norm = {normalize_for_dedup(q) for q in forbidden}
    leaks = [s.seed_id for s in seeds if normalize_for_dedup(s.query) in forbidden_norm]
    if leaks:
        raise AssertionError(f"Leakage detected in seed queries: {leaks}")

    output_dir.mkdir(parents=True, exist_ok=True)
    seeds_path = output_dir / "seed-queries.jsonl"
    jsonl = "".join(
        json.dumps(item.as_dict(), ensure_ascii=False) + "\n" for item in seeds
    )
    seeds_path.write_text(jsonl, encoding="utf-8")

    manifest = {
        "schema_version": "1",
        "count": len(seeds),
        "seed": seed,
        "forbidden_reference_count": len(forbidden),
        "leakage_count": 0,
        "by_slice": dict(Counter(item.slice for item in seeds)),
        "by_language": dict(Counter(item.language for item in seeds)),
        "by_taxonomy_mode": dict(Counter(item.taxonomy_mode for item in seeds)),
        "seed_queries_sha256": "sha256:"
        + hashlib.sha256(jsonl.encode("utf-8")).hexdigest(),
    }
    (output_dir / "seed-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = build_seeds(
        output_dir=args.output_dir, count=args.count, seed=args.seed
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
