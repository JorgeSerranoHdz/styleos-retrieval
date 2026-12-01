"""Development checks of the actual reader against known attribution hazards."""

import argparse
import json
from pathlib import Path

import serve_retrieval as demo
from run_query_expansion import write_json

from styleos.retrieval.cultural_routing import READER_PROMPT, supported_plan


def reader_cases():
    return [
        (
            "positive",
            "Steve McQueen personal style",
            "Steve McQueen wore suede jackets and polo shirts in his personal life.",
            True,
        ),
        (
            "contextual-positive",
            "Steve McQueen personal style",
            "Steve McQueen preferred casual clothes. His wardrobe included suede jackets, polo shirts, straight jeans and low leather shoes.",
            True,
        ),
        (
            "wrong-sense",
            "Nordcore clothing",
            "Normcore and Nordcore are different terms. This text only describes Normcore: plain T-shirts, straight jeans and unbranded sneakers. It gives no information about Nordcore.",
            False,
        ),
        (
            "wrong-person",
            "Steve McQueen personal style",
            "Steve McQueen attended the event. Another actor, not McQueen, wore a leather jacket and tall boots.",
            False,
        ),
        (
            "wrong-era",
            "Steve McQueen personal style in the 1960s",
            "This 2026 costume collection has leather jackets. No account of Steve McQueen's actual clothes is provided.",
            False,
        ),
        (
            "music-only",
            "Preppy clothing",
            "Preppy music playlists accompany study sessions. There is no information about clothes here.",
            False,
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--model-config", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    vocabulary = {p["product_type_name"] for p in demo.catalog().values()}
    cases = reader_cases()
    results = []

    def source_validate(raw, vocabulary):
        return demo.validate_plan(raw, vocabulary, source_descriptions=True)

    def run(generate):
        for name, query, text, expected in cases:
            passages = [
                {
                    "id": "p0",
                    "text": text,
                    "title": "Development fixture",
                    "published": None,
                }
            ]
            raw = generate(
                json.dumps(
                    {
                        "query": query,
                        "passages": passages,
                        "product_types": sorted(vocabulary),
                    }
                ),
                system=READER_PROMPT,
            )
            try:
                admitted = supported_plan(raw, passages, vocabulary, source_validate)
                result = {
                    "case": name,
                    "expected": expected,
                    "accepted": bool(admitted),
                    "raw": raw,
                }
            except (ValueError, KeyError, TypeError) as error:
                result = {
                    "case": name,
                    "expected": expected,
                    "accepted": False,
                    "raw": raw,
                    "error": str(error),
                }
            results.append(result)
            write_json(args.output / "results.json", results)

    if args.fake:
        run(lambda *_, **__: '{"observations": [], "plan": null}')
    else:
        with demo.planner(
            args.output, False, {}, local_model=args.model_config
        ) as generate:
            run(generate)
    print([(r["case"], r["accepted"], r["expected"]) for r in results])
    if not args.fake and any(r["accepted"] != r["expected"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
