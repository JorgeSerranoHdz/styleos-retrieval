"""Review R15 feeds with concealed assignments and evaluate the registered gate."""

import base64
import html
import itertools
import statistics
from collections import Counter
from pathlib import Path

from review_oracle_ceiling import build, digest, evaluate, reveal
from run_hosted_stylist import read
from run_query_expansion import write_json

LABELS = {"A": "Bonsai", "B": "Luna", "C": "Luna + web opcional"}


def audit_fields(job, fake):
    return {
        "serious_unsupported_claim": False if fake else None,
        "invented_handled": bool(job.get("question")) if fake else None,
        "misleading_source": False if fake else None,
        "note": "Fixture" if fake else "",
    }


def simulated_votes(directory):
    manifest = read(directory / "review.json")
    votes = {}
    for case, row in manifest["cases"].items():
        useful = {label: bool(ids) for label, ids in row["feeds"].items()}
        pairs = {}
        for a, b in itertools.combinations("XYZ", 2):
            winner = "tie" if useful[a] == useful[b] else a if useful[a] else b
            pairs[a + b] = {
                "winner": winner,
                "strength": "tie" if winner == "tie" else "clear",
                "reason": "Simulated only",
                "explicit_exclusion": False,
            }
        votes[case] = {
            "useful": useful,
            "pairs": pairs,
            "variety": {label: (1 if v else 0) for label, v in useful.items()},
        }
    write_json(
        directory / "assistant-votes.json",
        {"review_sha256": digest(directory / "review.json"), "cases": votes},
    )


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "median": None, "maximum": None}
    return {
        "n": len(values),
        "median": statistics.median(values),
        "maximum": max(values),
    }


def compare(result, jobs, audits, votes, assignment, literals_pass):
    actionable = list(result["cases"])
    choices = {}
    preferences = {}
    for low, high in ("AB", "AC", "BC"):
        counts = Counter()
        for case in actionable:
            row = result["cases"][case]
            comparison = next(x for x in row["comparisons"] if x["arms"] == [low, high])
            counts[comparison["winner"]] += 1
            if comparison["strength"] == "clear":
                counts[comparison["winner"] + "_clear"] += 1
        preferences[low + high] = dict(counts)
    for arm in "ABC":
        identifiers = [case + "-" + arm for case in actionable]
        coverage = sum(bool(jobs[k].get("ids")) for k in identifiers)
        useful = sum(result["cases"][case]["useful"][arm] for case in actionable)
        counts = Counter(preferences.get("A" + arm, {}))
        clear_families = set()
        exclusion_loss = False
        for case in actionable:
            pair = next(
                (
                    x
                    for x in result["cases"][case]["comparisons"]
                    if x["arms"] == ["A", arm]
                ),
                None,
            )
            if pair and pair["strength"] == "clear":
                if pair["winner"] == arm:
                    clear_families.add(result["cases"][case]["family"])
                else:
                    labels = "".join(
                        sorted(
                            label
                            for label, value in assignment[case].items()
                            if value in {"A", arm}
                        )
                    )
                    exclusion_loss |= votes[case]["pairs"][labels]["explicit_exclusion"]
        invented = [
            v["invented_handled"]
            for k, v in audits.items()
            if k.endswith("-" + arm) and k not in identifiers
        ]
        serious = sum(audits[k]["serious_unsupported_claim"] for k in identifiers)
        choices[arm] = {
            "resolved": coverage,
            "useful": useful,
            "clear_win_families": sorted(clear_families),
            "invented_pass": invented.count(True),
            "serious_unsupported_claims": serious,
            "passes": arm != "A"
            and literals_pass
            and coverage >= 10
            and len(invented) == 2
            and all(invented)
            and not serious
            and not exclusion_loss
            and len(clear_families) >= 2
            and counts[arm] > counts["A"]
            and useful >= choices["A"]["useful"],
        }
    web_gains = 0
    web_loss = False
    for case, row in result["cases"].items():
        pair = next(x for x in row["comparisons"] if x["arms"] == ["B", "C"])
        if pair["strength"] == "clear":
            web_gains += pair["winner"] == "C" and bool(
                jobs[case + "-C"].get("provider", {}).get("web_calls")
            )
            web_loss |= (
                pair["winner"] == "B" and audits[case + "-C"]["misleading_source"]
            )
    bc = Counter(preferences["BC"])
    if choices["B"]["passes"] and choices["C"]["passes"]:
        choice = "C" if web_gains >= 2 and bc["C"] > bc["B"] and not web_loss else "B"
    elif choices["B"]["passes"]:
        choice = "B"
    elif choices["C"]["passes"]:
        choice = "C"
    else:
        choice = "A"
    return choices, preferences, choice


def review(directory):
    manifest = read(directory / "manifest.json")
    ranks = read(directory / "rankings.json")
    if len(manifest["rows"]) != 16:
        raise ValueError("review requires the 16-case comparison")
    jobs = {
        job["id"]: read(directory / job["id"] / "result.json")
        for job in manifest["jobs"]
    }
    rows = [r for r in manifest["rows"] if r["family"] not in {"inventada", "prenda"}]
    audit_path = directory / "source-audit.json"
    if not audit_path.exists():
        write_json(
            audit_path,
            {
                j["id"]: audit_fields(jobs[j["id"]], manifest["fake"])
                for j in manifest["jobs"]
                if j["arm"] != "item"
            },
        )
    audits = read(audit_path)
    expected_audits = {j["id"] for j in manifest["jobs"] if j["arm"] != "item"}
    if set(audits) != expected_audits or any(
        type(a["serious_unsupported_claim"]) is not bool
        or type(a["invented_handled"]) is not bool
        or type(a["misleading_source"]) is not bool
        or not a["note"].strip()
        for a in audits.values()
    ):
        print("Complete source-audit.json before staging the masked photo review")
        return
    if not (directory / "review.json").exists():
        build(directory, rows=rows)
    votes_path = directory / "assistant-votes.json"
    if manifest["fake"] and not votes_path.exists():
        simulated_votes(directory)
    if not votes_path.exists():
        print("Complete assistant-votes.json against the masked review")
        return
    votes = read(votes_path)["cases"]
    panel = read(directory / "review.json")
    for case, row in votes.items():
        if set(row["variety"]) != set("XYZ") or any(
            type(v) is not int or not 0 <= v <= 10 for v in row["variety"].values()
        ):
            raise ValueError("invalid visual variety")
        feeds = panel["cases"][case]["feeds"]
        for pair, vote in row["pairs"].items():
            a, b = pair
            if type(vote["explicit_exclusion"]) is not bool:
                raise ValueError("missing visual error annotations")
            if any(row["useful"][s] and not feeds[s] for s in pair):
                raise ValueError("missing product feed cannot be useful")
            if bool(feeds[a]) != bool(feeds[b]):
                full = a if feeds[a] else b
                if row["useful"][full] and vote["winner"] != full:
                    raise ValueError("an empty feed loses against a useful feed")
    evaluate(directory)
    reveal(directory, labels=LABELS)
    result = read(directory / "assistant-evaluation.json")
    assignment = read(directory / "review-key.json")
    literals_pass = all(
        ranks[r["id"]]["A"]
        and ranks[r["id"]]["A"] == ranks[r["id"]]["B"] == ranks[r["id"]]["C"]
        for r in manifest["rows"]
        if r["mode"] == "item"
    )
    choices, preferences, choice = compare(
        result, jobs, audits, votes, assignment, literals_pass
    )
    telemetry = {}
    for j in manifest["jobs"]:
        item = jobs[j["id"]]
        provider = item.get("provider", {})
        route = j["arm"]
        if route == "C":
            route += (
                "-search"
                if provider.get("web_calls")
                else "-no-search"
                if "web_calls" in provider
                else "-unknown"
            )
        telemetry.setdefault(route, []).append(
            {
                "job": j["id"],
                "error": item.get("error"),
                "clarified": bool(item.get("question")),
                "planner_seconds": item.get("planner_seconds"),
                "encoder_seconds": item.get("encoder_seconds"),
                "rank_seconds": item.get("rank_seconds"),
                "seconds": item["end_to_end_seconds"],
                "searches": len(provider["web_calls"])
                if "web_calls" in provider
                else None,
                "usage": provider.get("usage"),
                "estimated_usd": provider.get("estimated_usd"),
            }
        )
    totals = {
        route: {
            "latency": stats([r["seconds"] for r in rows]),
            "cost_known": sum(r["estimated_usd"] is not None for r in rows),
            "estimated_usd": sum(
                r["estimated_usd"] for r in rows if r["estimated_usd"] is not None
            ),
        }
        for route, rows in telemetry.items()
    }
    families = {}
    for case, row in result["cases"].items():
        family = families.setdefault(row["family"], Counter())
        family["requests"] += 1
        for arm, useful in row["useful"].items():
            family[arm + "_useful"] += useful
        for pair in row["comparisons"]:
            family["".join(pair["arms"]) + "_" + pair["winner"]] += 1
    incremental = {}
    for arm in "BC":
        counts = preferences.get("A" + arm, {})
        clear_wins = counts.get(arm + "_clear", 0)
        pairs = [
            (jobs[case + "-A"], jobs[case + "-" + arm]) for case in result["cases"]
        ]
        times = [
            candidate["end_to_end_seconds"] - baseline["end_to_end_seconds"]
            for baseline, candidate in pairs
            if baseline["end_to_end_seconds"] is not None
            and candidate["end_to_end_seconds"] is not None
        ]
        costs = [
            candidate.get("provider", {}).get("estimated_usd") for _, candidate in pairs
        ]
        incremental[arm] = {
            "clear_wins": clear_wins,
            "paired_added_seconds": stats(times),
            "seconds_per_clear_win": sum(times) / clear_wins
            if clear_wins and len(times) == len(pairs)
            else None,
            "usd_per_clear_win": sum(costs) / clear_wins
            if clear_wins and None not in costs
            else None,
        }
    write_json(
        directory / "report.json",
        {
            "fake": manifest["fake"],
            "candidate": None if manifest["fake"] else choice,
            "literal_controls_pass": literals_pass,
            "arms": choices,
            "preferences": preferences,
            "by_family": families,
            "incremental_against_bonsai": incremental,
            "visual_variety": {
                case: {
                    assignment[case][label]: number
                    for label, number in row["variety"].items()
                }
                for case, row in votes.items()
            },
            "source_audit_sha256": digest(audit_path),
            "telemetry": telemetry,
            "totals": totals,
            "visual_review": result,
        },
    )
    cards = []
    for row in rows:
        image = directory / "revealed" / (row["id"] + ".jpg")
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        query = html.escape(row["query"])
        cards.append(
            f'<section><h2>{query}</h2><img alt="{query}" src="data:image/jpeg;base64,{data}"></section>'
        )
    status = "Simulación" if manifest["fake"] else "Auditoría visual"
    (directory / "review.html").write_text(
        f'<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{status} · StyleOS</title>'
        "<style>body{max-width:1400px;margin:2rem auto;padding:0 1rem;font-family:system-ui}img{max-width:100%;height:auto}section{border-top:1px solid #aaa}</style>"
        f"<main><h1>{status} · Estilista generalista</h1>"
        + "".join(cards)
        + "</main></html>"
    )
    print("wrote report.json and review.html")


if __name__ == "__main__":
    import sys

    review(Path(sys.argv[1]))
