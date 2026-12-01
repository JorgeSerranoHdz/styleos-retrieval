"""Prepare, run, and score the masked expansion-only R27 comparison."""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict, replace
from html import escape
from math import comb
from random import Random
from statistics import mean, median

from run_cultural_demo_r19 import (
    CONFIG,
    StylistLedger,
    decision,
    demo,
    digest,
    fake_transport,
    freeze,
    payload_for,
    read,
    reservation,
)
from run_query_expansion import write_json
from serve_styleos import STYLE_PROMPT

SPEC = demo.ROOT / "configs/evaluation/studies/query-expansion-r27-cases.json"
BASE = demo.ROOT / "data/derived/evaluation/query-expansion-r27"
ADDENDUM = """
For context alone, consider what a suitable generic outfit would be. If the
request also supplies a style cue or a setting with a distinctive dress context,
use it to change at least one of the first three garment searches in a visible
way. Adapt that garment to the occasion. Honor explicit requirements first.
When style is left open, favor suitable, combinable garments. Return the
existing plan format.
"""
TARGETS = {"estetica", "entorno", "referente"}
CONFIG = replace(CONFIG, max_calls=24, max_total_usd=0.40)
BATCHES = 3


def prepare(root, fake):
    rows = read(SPEC)
    expected = {
        "estetica": 8,
        "entorno": 8,
        "referente": 8,
        "neutro": 4,
        "requisito": 4,
        "ambigua": 4,
    }
    if (
        Counter(row["group"] for row in rows) != expected
        or len({row["id"] for row in rows}) != 36
        or len({row["query"] for row in rows}) != 36
    ):
        raise ValueError("Unexpected dataset composition")
    links = {row["pair"] for row in rows if "pair" in row}
    if len(links) < 6 or not links <= {r["id"] for r in rows if r["group"] in TARGETS}:
        raise ValueError("Missing contextual pairs")
    vocabulary = sorted({p["product_type_name"] for p in demo.catalog().values()})
    shuffled = rows.copy()
    Random(270).shuffle(shuffled)
    batches = [[] for _ in range(BATCHES)]
    requests = {}
    for i, row in enumerate(shuffled):
        for arm in "AB" if i % 2 == 0 else "BA":
            key = f"{row['id']}-{arm}"
            prompt = STYLE_PROMPT + (ADDENDUM if arm == "B" else "")
            requests[key] = payload_for(
                CONFIG, row["query"], prompt, vocabulary, web=False
            )
            batches[i % BATCHES].append(key)
    reserved = [
        sum(reservation(CONFIG, requests[key]) for key in batch) for batch in batches
    ]
    if max(reserved) > CONFIG.max_total_usd or sum(reserved) > 1.10:
        raise ValueError("R27 reservation exceeded")
    for row in rows:
        key = row["id"]
        a, b = (requests[f"{key}-{arm}"] for arm in "AB")
        if b != a | {"instructions": STYLE_PROMPT + ADDENDUM}:
            raise ValueError("Payloads vary outside the intervention")
    manifest = {
        "rows": rows,
        "requests": requests,
        "batches": batches,
        "reserved_usd": reserved,
        "config": asdict(CONFIG),
        "fake": fake,
        "dataset_sha256": digest(SPEC),
        "schedule_seed": 270,
        "mask_seed": 271,
    }
    freeze(root, manifest)
    print(f"{len(requests)} plans, USD {sum(reserved):.5f} reserved", flush=True)
    return manifest


def run_batch(root, manifest, number):
    batch = root / f"batch-{number}"
    raw = batch / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    ledger = StylistLedger(
        batch, CONFIG, transport=fake_transport if manifest["fake"] else None
    )
    transport = ledger.transport

    def capture(payload, secret, timeout):
        response = transport(payload, secret, timeout)
        write_json(raw / f"{key}.json", response)
        return response

    ledger.transport = capture
    os.environ.pop("OPENAI_API_KEY", None)
    path = batch / "plans.json"
    results = read(path) if path.exists() else {}
    vocab = {p["product_type_name"] for p in demo.catalog().values()}
    for key in manifest["batches"][number - 1]:
        if key in results:
            continue
        audit = ledger.call(key, manifest["requests"][key])
        error = audit.get("error")
        record = {
            "seconds": audit.get("seconds"),
            "usd": audit.get("estimated_usd"),
            "usage": audit.get("usage"),
        }
        if error:
            invalid = {"refusal", "incomplete_or_missing_json", "tool_limit_exceeded"}
            kind = (
                "invalid"
                if error in invalid and audit.get("status") != "failed"
                else "service"
            )
            record |= {"status": kind, "error": error}
        else:
            try:
                record |= decision(audit, vocab)
                record["status"] = "question" if "question" in record else "plan"
            except (KeyError, TypeError, ValueError):
                record |= {"status": "invalid", "error": "invalid_decision"}
        results[key] = record
        write_json(path, results)
        print(key, record["status"], flush=True)


def collect(root):
    data = {}
    for number in range(1, BATCHES + 1):
        data.update(read(root / f"batch-{number}/plans.json"))
    return data


def mask(root, manifest):
    data = collect(root)
    if set(data) != set(manifest["requests"]):
        raise ValueError("Comparison is incomplete")
    rng = Random(manifest["mask_seed"])
    assignment, blind = {}, []
    targets = {
        row["id"]: row["anchor"] for row in manifest["rows"] if row["group"] in TARGETS
    }
    for row in manifest["rows"]:
        key = row["id"]
        sides = list("AB")
        rng.shuffle(sides)
        assignment[key] = dict(zip("XY", sides, strict=True))
        arms = {}
        for label, arm in assignment[key].items():
            plan = data[f"{key}-{arm}"]
            arms[label] = {"status": plan["status"]}
            if "plan" in plan:
                arms[label]["searches"] = plan["plan"]["searches"]
            if "question" in plan:
                arms[label]["question"] = plan["question"]
        blind.append(
            row | {"paired_anchor": targets.get(row.get("pair")), "plans": arms}
        )
    write_json(root / "blind.json", blind)
    write_json(root / "assignment.json", assignment)


def significant(wins, losses):
    count = wins + losses
    tail = sum(comb(count, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**count)


def score(root, manifest):
    expected = read(root / "seal.json")
    if expected != {name: digest(root / name) for name in ("blind.json", "votes.json")}:
        raise ValueError("Sealed files have changed")
    assignment = read(root / "assignment.json")
    masked = read(root / "blind.json")
    voted = read(root / "votes.json")
    if set(voted) != {row["id"] for row in masked}:
        raise ValueError("Votes are incomplete or duplicated")
    data = collect(root)
    tallies = Counter()
    fractions = {}
    control_losses, hard_regressions, serious_regressions = [], [], []
    cases = []
    for row in masked:
        key, group = row["id"], row["group"]
        graded = {}
        if set(voted[key]) != {"X", "Y"}:
            raise ValueError("Expected both masked alternatives")
        for label, arm in assignment[key].items():
            anchor, context, requirements, serious, note = voted[key][label]
            plan = row["plans"][label]
            if (
                type(anchor) is not int
                or not 0 <= anchor <= min(3, len(plan.get("searches", [])))
                or any(type(x) is not bool for x in (context, requirements, serious))
                or not isinstance(note, str)
                or not note.strip()
            ):
                raise ValueError(f"Invalid vote for {key} {label}")
            status = plan["status"]
            allowed = (
                ("plan", "question") if row.get("policy") == "aclarar" else ("plan",)
            )
            passed = (
                status in allowed
                and context
                and requirements
                and (anchor > 0 or group not in TARGETS)
            )
            graded[arm] = {
                "pass": passed,
                "anchor": anchor,
                "context": context,
                "requirements": requirements,
                "serious": serious,
                "status": status,
                "note": note,
            }
        a, b = graded["A"], graded["B"]
        cases.append({"id": key, "group": group, **graded})
        if b["serious"] and not a["serious"]:
            serious_regressions.append(key)
        if row["requirements"] and a["requirements"] and not b["requirements"]:
            hard_regressions.append(key)
        if "service" in (a["status"], b["status"]):
            tallies["infra"] += 1
            tallies["target_infra"] += group in TARGETS
            if group not in TARGETS:
                control_losses.append(key)
            continue
        bucket = fractions.setdefault(group, {"A": 0, "B": 0, "n": 0})
        bucket["n"] += 1
        for arm in "AB":
            bucket[arm] += graded[arm]["pass"]
        if group in TARGETS:
            transition = (a["pass"], b["pass"])
            tallies[
                (
                    "win"
                    if transition == (False, True)
                    else "loss"
                    if transition == (True, False)
                    else "tie"
                )
            ] += 1
            tallies["A"] += a["pass"]
            tallies["B"] += b["pass"]
        elif a["pass"] and not b["pass"]:
            control_losses.append(key)
    performance = {}
    for arm in "AB":
        selected = [
            v
            for k, v in data.items()
            if k.endswith("-" + arm) and v["status"] != "service"
        ]
        spans = [v["seconds"] for v in selected if v["seconds"] is not None]
        costs = [v["usd"] for v in selected if v["usd"] is not None]
        performance[arm] = {
            "median_seconds": median(spans) if spans else None,
            "mean_usd": mean(costs) if costs else None,
            "cost_coverage": len(costs),
            "time_coverage": len(spans),
            "measurable_plans": len(selected),
        }
    cost_time = (
        all(
            performance[a][metric] is not None
            for a in "AB"
            for metric in ("mean_usd", "median_seconds")
        )
        and all(
            row["cost_coverage"] == row["time_coverage"] == row["measurable_plans"]
            for row in performance.values()
        )
        and all(
            performance["B"][m] <= 1.20 * performance["A"][m]
            for m in ("mean_usd", "median_seconds")
        )
    )
    wins, losses = tallies["win"], tallies["loss"]
    pessimistic_losses = losses + tallies["target_infra"]
    p = significant(wins, losses)
    adopted = (
        tallies["infra"] <= 2
        and wins - pessimistic_losses >= 6
        and significant(wins, pessimistic_losses) < 0.05
        and not (control_losses or hard_regressions or serious_regressions)
        and cost_time
    )
    report = {
        "tallies": dict(tallies),
        "p": p,
        "conservative_p": significant(wins, pessimistic_losses),
        "per_group": fractions,
        "control_losses": control_losses,
        "requirements_losses": hard_regressions,
        "serious_regressions": serious_regressions,
        "performance": performance,
        "cost_time_pass": cost_time,
        "adopt": adopted,
        "cases": cases,
    }
    write_json(root / "score.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))


def render(root):
    report = read(root / "score.json")
    masked = {row["id"]: row for row in read(root / "blind.json")}
    data = collect(root)
    html = [
        """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Expansión de consultas R27 · StyleOS</title>
<style>
*{box-sizing:border-box}body{background:#f6f5ef;color:#24312a;font:16px/1.5 system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem}h1{font-family:Georgia,serif}
h2,h3{margin:.45rem 0}details{border-top:1px solid #aeb5ac;padding:1rem 0}summary{cursor:pointer;font-weight:650}small{color:#526056}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}article{background:white;padding:1rem}
li{margin:.45rem 0}mark{background:#e1f0d5;color:inherit}
@media(max-width:640px){.pair{grid-template-columns:1fr}}
</style><main><h1>Qué buscó el planificador</h1>
<p>Comparación de 36 peticiones en Terra. Se marca la primera búsqueda que acredita el rasgo definido para cada caso.</p>"""
    ]
    for case in report["cases"]:
        row = masked[case["id"]]
        name = escape(row["query"])
        verdict_a, verdict_b = case["A"]["pass"], case["B"]["pass"]
        opened = " open" if verdict_a != verdict_b or not verdict_a else ""
        html.append(
            f"<details{opened}><summary>{name}</summary><p>{escape(row['context'])}</p>"
        )
        if row["anchor"]:
            html.append(
                f"<p><small>Rasgo evaluado. {escape(row['anchor'])}</small></p>"
            )
        html.append('<div class="pair">')
        for arm, heading in (("A", "Prompt actual"), ("B", "Contraste de estilo")):
            plan = data[f"{row['id']}-{arm}"]
            vote = case[arm]
            state = "Aprobado" if vote["pass"] else "Fallo"
            html.append(
                f"<article><h3>{heading}</h3><p><b>{state}</b> · {escape(vote['note'])}</p>"
            )
            if "plan" in plan:
                html.append("<ol>")
                for index, branch in enumerate(plan["plan"]["searches"], 1):
                    label = escape(branch["description"])
                    if index == vote["anchor"]:
                        label = f"<mark>{label}</mark>"
                    html.append(f"<li>{label}</li>")
                html.append("</ol>")
            else:
                html.append(f"<p>{escape(plan.get('question') or plan['status'])}</p>")
            html.append("</article>")
        html.append("</div></details>")
    html.append("</main></html>")
    (root / "review.html").write_text("\n".join(html), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "run", "mask", "seal", "score", "render")
    )
    parser.add_argument("--batch", type=int, choices=range(1, 4))
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    root = BASE / ("fake" if args.fake else "official")
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(root, args.fake)
        return
    manifest = read(root / "manifest.json")
    if manifest["dataset_sha256"] != digest(SPEC):
        raise ValueError("Dataset changed after freeze")
    if args.stage == "run":
        if args.batch is None:
            parser.error("run requires --batch")
        run_batch(root, manifest, args.batch)
    elif args.stage == "mask":
        mask(root, manifest)
    elif args.stage == "seal":
        seal = {name: digest(root / name) for name in ("blind.json", "votes.json")}
        path = root / "seal.json"
        if path.exists() and read(path) != seal:
            raise ValueError("Votes are already sealed")
        write_json(path, seal)
        print(seal)
    elif args.stage == "score":
        score(root, manifest)
    else:
        render(root)


if __name__ == "__main__":
    main()
