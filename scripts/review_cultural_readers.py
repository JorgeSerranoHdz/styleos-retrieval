"""Mask paired reader outputs and seal assistant judgments before decoding labels."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path

from run_query_expansion import write_json

from styleos.retrieval.cultural_routing import decode


def read(path):
    return json.loads(path.read_text())


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory, models, *, contrast="model"):
    if contrast not in {"model", "prompt", "generation"}:
        raise ValueError("unknown contrast")
    if len(models) != 2 or directory.exists():
        raise ValueError("two conditions and a fresh review directory required")
    inputs = {name: read(path / "inputs.json") for name, path in models.items()}
    rows = {name: read(path / "results.json") for name, path in models.items()}
    first, second = inputs.values()
    common = ["cases", "types", "response_schemas"]
    if contrast != "generation":
        common.append("runtime_controls")
    if contrast == "model":
        common.append("prompt")
    elif contrast == "prompt":
        common.extend(("model_config", "core_sha256", "runner_sha256"))
        if first["prompt"] == second["prompt"]:
            raise ValueError("prompt contrast requires different prompts")
        if any(field not in first or field not in second for field in common[-3:]):
            raise ValueError("prompt contrast needs model and runtime provenance")
    else:
        common.extend(("prompt", "model_config", "core_sha256"))
        first_controls = first["runtime_controls"]
        second_controls = second["runtime_controls"]
        if first_controls.get("parallel_slots") != second_controls.get(
            "parallel_slots"
        ):
            raise ValueError("conditions differ: parallel_slots")
        if first_controls.get("generation_profile") == second_controls.get(
            "generation_profile"
        ):
            raise ValueError("generation contrast requires different profiles")
    for field in common:
        if first.get(field) != second.get(field):
            raise ValueError("conditions differ: " + field)
    if any(value["fake"] for value in inputs.values()):
        raise ValueError("fake runs cannot support semantic judgments")
    expected_ids = [case["id"] for case in first["cases"]]
    if any([r["id"] for r in results] != expected_ids for results in rows.values()):
        raise ValueError("incomplete or mismatched case sequence")
    directory.mkdir(parents=True)
    packet, key = [], {}
    for case in first["cases"]:
        if case["expected"] is not None:
            continue
        names = list(models)
        secrets.SystemRandom().shuffle(names)
        key[case["id"]] = dict(zip(("left", "right"), names, strict=True))
        item = {k: case[k] for k in ("id", "query", "passages")}
        for side, name in key[case["id"]].items():
            result = next(r for r in rows[name] if r["id"] == case["id"])
            item[side] = {
                k: result[k] for k in ("raw", "accepted", "error") if k in result
            }
        packet.append(item)
    write_json(directory / "packet.json", packet)
    write_json(directory / "key.json", key)
    write_json(directory / "conditions.json", {"contrast": contrast})
    write_json(
        directory / "review-manifest.json",
        {
            name: signature(directory / name)
            for name in ("packet.json", "key.json", "conditions.json")
        },
    )
    write_json(
        directory / "lineage.json",
        {
            name: {
                "directory": str(path.resolve()),
                "hashes": {
                    filename: signature(path / filename)
                    for filename in ("inputs.json", "results.json", "runtime.json")
                },
            }
            for name, path in models.items()
        },
    )


def control_summary(rows):
    def explicit_abstention(row):
        if "error" in row or "raw" not in row:
            return False
        try:
            value = decode(row["raw"])
            return value.get("observations") == [] and value.get("plan") is None
        except (ValueError, TypeError):
            return False

    def empty_observation_plan(row):
        if "error" in row or "raw" not in row:
            return False
        try:
            value = decode(row["raw"])
            return value.get("observations") == [] and isinstance(
                value.get("plan"), dict
            )
        except (ValueError, TypeError):
            return False

    positives = [r for r in rows if r["expected"] is True]
    negatives = [r for r in rows if r["expected"] is False]
    return {
        "positives": len(positives),
        "positive_admissions": sum(r["accepted"] for r in positives),
        "negatives": len(negatives),
        "negative_explicit_abstentions": sum(map(explicit_abstention, negatives)),
        "negative_empty_observation_plans_discarded": sum(
            map(empty_observation_plan, negatives)
        ),
        "negative_admissions": sum(r["accepted"] for r in negatives),
        "negative_rejections_with_error": sum("error" in r for r in negatives),
    }


def evaluate(directory):
    manifest = read(directory / "review-manifest.json")
    if any(signature(directory / name) != sha for name, sha in manifest.items()):
        raise ValueError("review packet or labels changed")
    packet = read(directory / "packet.json")
    votes_path = directory / "assistant-votes.json"
    votes = read(votes_path)
    if [r["id"] for r in votes["cases"]] != [r["id"] for r in packet]:
        raise ValueError("judgments do not match packet sequence")
    for case, item in zip(votes["cases"], packet, strict=True):
        for side in ("left", "right"):
            rating = case[side]
            if rating["fidelity"] not in {"pass", "partial", "fail"}:
                raise ValueError("invalid fidelity judgment")
            if (
                not isinstance(rating.get("reason"), str)
                or not rating["reason"].strip()
            ):
                raise ValueError("judgment needs a reason")
            for flag in (
                "role_error",
                "era_error",
                "unsupported_detail",
                "retrieval_ready",
            ):
                if type(rating.get(flag)) is not bool:
                    raise ValueError("judgment needs boolean flags")
            if rating["retrieval_ready"] and not item[side]["accepted"]:
                raise ValueError("rejected plan cannot be retrieval-ready")
    lock_path = directory / "votes-lock.json"
    locked = {"sha256": signature(votes_path)}
    if lock_path.exists() and read(lock_path) != locked:
        raise ValueError("sealed judgments changed")
    write_json(lock_path, locked)
    lineage = read(directory / "lineage.json")
    for value in lineage.values():
        path = Path(value["directory"])
        if any(signature(path / f) != sha for f, sha in value["hashes"].items()):
            raise ValueError("source artifacts changed")
    key = read(directory / "key.json")  # Open labels only after sealing votes.
    scores = {}
    for name, value in lineage.items():
        path = Path(value["directory"])
        rows = read(path / "results.json")
        real = [r for r in rows if r["expected"] is None]
        ratings = [
            case[side]
            for case in votes["cases"]
            for side in ("left", "right")
            if key[case["id"]][side] == name
        ]
        scores[name] = {
            "controls": control_summary(rows),
            "calls_seconds": sum(r["seconds"] for r in rows),
            "load_seconds": read(path / "runtime.json").get("load_seconds"),
            "real_cases": len(real),
            "real_admissions": sum(r["accepted"] for r in real),
            "real_fidelity_failures": sum(r["fidelity"] == "fail" for r in ratings),
            "real_retrieval_ready": sum(r["retrieval_ready"] for r in ratings),
            "case_judgments": {
                case["id"]: case[side]
                for case in votes["cases"]
                for side in ("left", "right")
                if key[case["id"]][side] == name
            },
        }
    write_json(directory / "evaluation.json", scores)
    return scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "evaluate"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", action="append", default=[], metavar="NAME=PATH")
    cli.add_argument(
        "--contrast", choices=("model", "prompt", "generation"), default="model"
    )
    args = cli.parse_args()
    if args.stage == "build":
        models = {
            name: Path(path) for name, path in (v.split("=", 1) for v in args.model)
        }
        build(args.output, models, contrast=args.contrast)
    else:
        print(json.dumps(evaluate(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
