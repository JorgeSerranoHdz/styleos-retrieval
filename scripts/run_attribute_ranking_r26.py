"""Compare the attribute candidate and R22 on new and archived vectors."""

import argparse
from itertools import chain

import numpy as np
from attribute_ranker import AttributeRanker
from audit_catalog_scope import vector_cases
from compare_structured_planner_r26 import BASE, SPEC
from replay_compound_types_r21 import BASE as R21
from replay_compound_types_r21 import r21_cases
from run_catalog_recall import render_comparison
from run_cultural_demo_r19 import experiment
from run_everyday_demo_r24 import BASE as R24
from run_everyday_demo_r24 import SPEC as R24_SPEC
from run_query_expansion import write_json
from run_styleos_r23 import demo, read


def everyday_cases():
    root = R24 / "official"
    results = read(root / "results.json")
    for index, row in enumerate(read(R24_SPEC)):
        raw = results[row["query"]]
        ids = ["hm:" + p["id"] for p in raw["products"]]
        target = root / f"batch-{index // 6 + 1}" / str(index % 6 + 1)
        vectors = np.load(target / "vectors.npy", allow_pickle=False)
        if [s["description"] for s in raw["plan"]["searches"]] != read(
            target / "texts.json"
        ):
            raise ValueError("R24 vectors differ from saved descriptions")
        yield "r24", row["id"], row["query"], raw["plan"], ids, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    root = BASE / ("fake" if args.fake else "official") / "ranking"
    if args.transfer:
        root = root / "transfer"
    root.mkdir(parents=True, exist_ok=True)
    sample = (
        read(SPEC.with_name("attribute-transfer-r26.json"))
        if args.transfer
        else read(SPEC)["ranking"]
    )
    searches = [{"description": row["text"], "types": [row["kind"]]} for row in sample]
    if not args.replay and not (root / "vectors.npy").exists():
        with experiment.model_lock():
            experiment.rank_isolated(
                root,
                {"mode": "ideas", "query": "R26 attribute audit"},
                {"searches": searches},
                args.fake,
            )
    if read(root / "texts.json") != [s["description"] for s in searches]:
        raise ValueError("R26 vector texts differ from the sample")
    vectors = np.load(root / "vectors.npy", allow_pickle=False)
    m = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    catalog = demo.catalog()
    ranker = AttributeRanker(m, catalog)
    rows, changes = [], []
    for case, search, vector in zip(sample, searches, vectors, strict=True):
        typed = demo.rank_branches(m, catalog, [search], [vector])
        old = ranker.recall.repair(typed, [search], [vector])
        new = ranker.repair(typed, [search], [vector])
        if case.get("control") and old != new:
            raise ValueError(f"Changed a frozen control: {case['id']}")
        rows.append(case | {"r22": old, "candidate": new})
        if old[:1] != new[:1]:
            changes.append({"description": case["text"], "r20": old, "candidate": new})
        print(case["id"], old[:1], new[:1])
    write_json(root / "paired.json", rows)
    historical = []
    for study, case, query, plan, ids, vectors in chain(
        vector_cases(), r21_cases(R21 / "official"), everyday_cases()
    ):
        if not ids:
            continue
        if plan:
            searches = plan["searches"]
            typed = demo.rank_branches(m, catalog, searches, vectors)
            old = ranker.recall.repair(typed, searches, vectors)
            new = ranker.repair(typed, searches, vectors)
        else:
            typed = old = new = demo.rank_direct(m, vectors[0])
        n = len(ids)
        expected = old if study == "r24" else typed
        if expected[:n] != ids:
            raise ValueError(f"Stored reference mismatch {study}/{case}")
        historical.append(
            {
                "study": study,
                "case": case,
                "query": query,
                "r22": old[:n],
                "candidate": new[:n],
            }
        )
        if old[:n] != new[:n]:
            for i, (a, b) in enumerate(zip(old[:n], new[:n], strict=True), 1):
                if a != b:
                    print(study, case, i, a, b)
                    changes.append(
                        {
                            "description": f"{query} · Puesto {i}",
                            "r20": [a],
                            "candidate": [b],
                        }
                    )
    write_json(root / "historical.json", historical)
    render_comparison(
        root,
        changes,
        catalog,
        before_label="R22",
        after_label="R26 candidato",
        title="Subtipo y corte en StyleOS",
    )
    print(f"{len(historical)} saved feeds and {len(sample)} new branches", flush=True)


if __name__ == "__main__":
    main()
