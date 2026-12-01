"""Publish masked R19 product photos and seal visual judgments before reveal."""

import argparse
import base64
import hashlib
import io
import secrets
from collections import Counter
from html import escape
from statistics import median

from PIL import Image, ImageOps
from run_cultural_demo_r19 import BASE, RUBRIC, demo, digest, prepare, read, write_json

SHELL = """<!doctype html>
<html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Auditoría visual · StyleOS</title>
<style>
*{box-sizing:border-box}
body{font:16px/1.45 system-ui;margin:2rem auto;padding:0 1rem;max-width:1500px;color:#191919;background:#faf9f5}
h1,h2{font-family:Georgia,serif;line-height:1.2}h2{font-size:1.35rem}
section{padding:1rem 0 2rem;border-top:1px solid #b8b5ae}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,105px),1fr));gap:.45rem}
figure{margin:0;background:white;padding:.4rem;overflow-wrap:anywhere}
img{display:block;width:100%;height:145px;object-fit:contain}
figcaption{font-size:.78rem}
nav{display:flex;gap:.8rem;flex-wrap:wrap;margin-bottom:1rem}
a{color:#284675}
</style>
<main><h1>Auditoría visual de StyleOS</h1>
"""


def review(directory, manifest):
    ranks_path = directory / "rankings.json"
    ranks = read(ranks_path)
    key_path = directory / "review-key.json"
    if key_path.exists():
        assignments = read(key_path)
    else:
        assignments = {}
        random = secrets.SystemRandom()
        # Balance each meaningful comparison block independently.
        for cases in (range(1, 7), range(7, 9), range(9, 11), range(11, 13)):
            orders = ["AB", "BA"] * (len(cases) // 2)
            random.shuffle(orders)
            for case, order in zip(cases, orders, strict=True):
                assignments[f"{case:02}"] = dict(zip("XY", order, strict=True))
        write_json(key_path, assignments)

    catalog = demo.catalog()
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    rubric = read(RUBRIC)
    rows = manifest["rows"]
    parts = [SHELL]
    if manifest["fake"]:
        parts.append("<p>Simulación para comprobar la galería.</p>")
    links = [f'<a href="#c{row["id"]}">{row["id"]}</a>' for row in rows]
    parts.append('<nav aria-label="Consultas">' + " ".join(links) + "</nav>")
    public = {}
    for row in rows:
        case = row["id"]
        parts.append(f'<section id="c{case}"><h2>{case} · {escape(row["query"])}</h2>')
        parts.append('<div class="pair">' if row["mode"] == "ideas" else "<div>")
        sides = {}
        for label, arm in assignments.get(case, {"Directa": "item"}).items():
            outcome = read(directory / f"{case}-{arm}" / "result.json")
            ids = ranks[case]["A" if arm == "item" else arm]
            if outcome.get("ids", []) != ids:
                raise ValueError("Review results differ from replay")
            sides[label] = {"ids": ids}
            parts.append(f"<div><h3>{label}</h3>")
            if not ids:
                message = outcome.get("question", "Sin prendas disponibles.")
                parts.append(f"<p>{escape(message)}</p>")
                sides[label]["question"] = outcome.get("question")
            parts.append('<div class="grid">')
            for rank, identifier in enumerate(ids, 1):
                item = catalog[identifier]
                caption = escape(
                    f"{rank}. {item['product_name']} · {item['colour_group_name']}"
                )
                with Image.open(photos / (item["article_id"] + ".jpg")) as picture:
                    thumb = ImageOps.contain(picture.convert("RGB"), (280, 310))
                stream = io.BytesIO()
                thumb.save(stream, format="JPEG", quality=87)
                encoded = base64.b64encode(stream.getvalue()).decode("ascii")
                parts.append(
                    f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{caption}">'
                    f"<figcaption>{caption}</figcaption></figure>"
                )
            parts.append("</div></div>")
        parts.append("</div></section>")
        public[case] = {**row, **rubric[case], "sides": sides}
    parts.append("</main></html>")
    gallery = directory / "review.html"
    gallery_bytes = "\n".join(parts).encode()
    masked = {
        "fake": manifest["fake"],
        "rankings_sha256": digest(ranks_path),
        "assignment_sha256": digest(key_path),
        "gallery_sha256": hashlib.sha256(gallery_bytes).hexdigest(),
        "cases": public,
    }
    review_path = directory / "review.json"
    if review_path.exists() and read(review_path) != masked:
        raise ValueError("Existing masked review differs")
    gallery.write_bytes(gallery_bytes)
    write_json(review_path, masked)
    print(f"Published masked gallery with {len(public)} cases")


def check_match(match, ids, depth):
    if match is None:
        return
    rank = match["rank"]
    if type(rank) is not int or not 1 <= rank <= min(len(ids), depth):
        raise ValueError("Invalid position in judgment")
    if ids[rank - 1] != match["id"] or not match["evidence"].strip():
        raise ValueError("Judgment missing identifiable visual evidence")


def seal(directory):
    review_path = directory / "review.json"
    masked = read(review_path)
    votes_path = directory / "assistant-votes.json"
    votes = read(votes_path)
    if votes["review_sha256"] != digest(review_path):
        raise ValueError("Votes refer to another review")
    if digest(directory / "review.html") != masked["gallery_sha256"]:
        raise ValueError("Gallery changed")
    if digest(directory / "rankings.json") != masked["rankings_sha256"]:
        raise ValueError("Rankings changed")
    ideas = {case for case, row in masked["cases"].items() if row["mode"] == "ideas"}
    if set(votes["cases"]) != ideas:
        raise ValueError("Judgments must cover every ideas query")
    for case, labels in votes["cases"].items():
        if set(labels) != {"X", "Y"}:
            raise ValueError("Both sides must be judged")
        for label, vote in labels.items():
            side = masked["cases"][case]["sides"][label]
            ids = side["ids"]
            cues, supporting = vote["cues"], vote["supporting"]
            cultural = int(case) <= 8
            ordinary = case in {"09", "10"}
            if len(cues) != (2 if cultural else 0) or not vote["reason"].strip():
                raise ValueError("Incomplete cue judgments")
            if type(vote["violations"]) is not int or vote["violations"] < 0:
                raise ValueError("Invalid violation count")
            if (
                type(vote["useful"]) is not bool
                or type(vote["clarification"]) is not bool
            ):
                raise ValueError("Expected boolean judgments")
            for match in cues:
                check_match(match, ids, 10)
            for match in supporting:
                check_match(match, ids, 5)
                if match is None:
                    raise ValueError("Supporting evidence requires a match")
            support_ids = {match["id"] for match in supporting}
            if cultural and cues[0] is not None:
                support_ids.discard(cues[0]["id"])
            if vote["useful"] and (
                not ids
                or vote["violations"]
                or (cultural and (cues[0] is None or not support_ids))
                or (ordinary and len(support_ids) < 2)
                or (not cultural and not ordinary)
            ):
                raise ValueError("Usefulness judgment lacks required evidence")
            if vote["clarification"] and (
                int(case) < 11 or not side.get("question") or ids
            ):
                raise ValueError("Invalid clarification judgment")
    current = {
        "review_sha256": digest(review_path),
        "votes_sha256": digest(votes_path),
    }
    seal_path = directory / "votes-seal.json"
    if seal_path.exists() and read(seal_path) != current:
        raise ValueError("Sealed judgment changed")
    write_json(seal_path, current)
    return masked, votes["cases"], current


def timing(values):
    values = [value for value in values if value is not None]
    return {
        "n": len(values),
        "median": median(values) if values else None,
        "max": max(values, default=None),
    }


def report(directory, manifest):
    masked, votes, current_seal = seal(directory)
    key = directory / "review-key.json"
    if digest(key) != masked["assignment_sha256"]:
        raise ValueError("Assignment changed")
    assignments = read(key)
    wins = Counter()
    families = set()
    useful = Counter()
    clarifications = Counter()
    abstentions_required = {"11", "12"}
    rows = {}
    catalog = demo.catalog()
    for case, labels in votes.items():
        by_arm = {assignments[case][label]: vote for label, vote in labels.items()}
        row = {}
        for arm, vote in by_arm.items():
            outcome = read(directory / f"{case}-{arm}" / "result.json")
            cues = [match["rank"] for match in vote["cues"] if match]
            ids = outcome.get("ids", [])
            products = [catalog[identifier] for identifier in ids]
            row[arm] = {
                **vote,
                "top5": sum(rank <= 5 for rank in cues),
                "top10": len(cues),
                "types": sorted({p["product_type_name"] for p in products}),
                "repeated_design_slots": len(ids)
                - len({p["product_code"] for p in products}),
            }
            useful[arm] += vote["useful"]
            clarifications[arm] += (
                vote["clarification"] if case in abstentions_required else 0
            )
        if int(case) <= 6:
            score = {arm: (row[arm]["top5"], row[arm]["top10"]) for arm in "AB"}
            if score["A"] == score["B"]:
                winner = "tie"
            else:
                winner = max(score, key=score.__getitem__)
            wins[winner] += 1
            if winner == "B":
                families.add(masked["cases"][case]["family"])
            row["winner"] = winner
        rows[case] = row

    audit_path = directory / "attribution-audit.json"
    new_severe = None
    attribution = None
    if audit_path.is_file():
        audit = read(audit_path)
        if audit["votes_sha256"] != current_seal["votes_sha256"] or set(
            audit["cases"]
        ) != set(votes):
            raise ValueError("Attribution audit must cover the sealed comparison")
        for findings in audit["cases"].values():
            if (
                set(findings) != {"A", "B", "new_in_B"}
                or not all(isinstance(findings[arm], str) for arm in "AB")
                or type(findings["new_in_B"]) is not bool
                or (findings["new_in_B"] and not findings["B"].strip())
            ):
                raise ValueError(
                    "Describe severe facts by arm or enter an empty string"
                )
        attribution = audit["cases"]
        new_severe = sum(f["new_in_B"] for f in attribution.values())

    criteria = {
        "net_cultural_wins": wins["B"] - wins["A"] >= 2,
        "winning_families": len(families) >= 2,
        "cultural_usefulness": sum(rows[f"{i:02}"]["B"]["useful"] for i in range(1, 7))
        >= 4,
        "overall_usefulness": useful["B"] >= useful["A"],
        "ordinary_requests": all(rows[case]["B"]["useful"] for case in ("09", "10")),
        "unknown_references": clarifications["B"] == 2,
        "no_new_severe_attribution": new_severe == 0,
    }
    timings = {}
    for arm in "AB":
        results = [
            read(directory / f"{row['id']}-{arm}" / "result.json")
            for row in manifest["rows"]
            if row["mode"] == "ideas"
        ]
        stages = (
            "planner_seconds",
            "encoder_seconds",
            "rank_seconds",
            "end_to_end_seconds",
        )
        timings[arm] = {
            "all": {stage: timing([r.get(stage) for r in results]) for stage in stages},
            "feeds": {
                stage: timing([r.get(stage) for r in results if r.get("ids")])
                for stage in stages
            },
            "estimated_api_usd": sum(r.get("api_usd") or 0 for r in results),
        }
    pending = new_severe is None
    result = {
        "fake": manifest["fake"],
        "seal": current_seal,
        "decision": "pending_attribution_audit"
        if pending
        else ("review_terra_with_owner" if all(criteria.values()) else "keep_bonsai"),
        "criteria": criteria,
        "attribution": attribution,
        "primary_wins": dict(wins),
        "useful": dict(useful),
        "clarifications": dict(clarifications),
        "timings": timings,
        "cases": rows,
    }
    write_json(directory / "report.json", result)
    print(f"Recorded decision: {result['decision']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("review", "seal", "report"))
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    result_dir = BASE / ("fake" if args.fake else "official")
    manifest = prepare(result_dir, args.fake)
    if args.stage == "review":
        review(result_dir, manifest)
    elif args.stage == "seal":
        seal(result_dir)
    else:
        report(result_dir, manifest)
