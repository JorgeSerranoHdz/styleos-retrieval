"""Reproduce the six-query StyleOS owner review with embedded local photos."""

import argparse
import base64
import fcntl
import hashlib
import io
import json
import os
import time
from dataclasses import replace
from html import escape

import numpy as np
import serve_retrieval as demo
from catalog_recall_ranker import CatalogRecallRanker
from catalog_scope_ranker import CatalogScopeRanker
from PIL import Image, ImageOps
from run_cultural_demo_r19 import (
    CONFIG,
    PROMPT,
    StylistLedger,
    experiment,
    fake_transport,
    payload_for,
    provider_result,
    reservation,
)
from run_query_expansion import write_json

QUERIES = (
    "los ramones",
    "lenny kravitz",
    "johnny depp",
    "paul mccartney en 1970",
    "techbro de oficina",
    "moderno de malasaña",
)


def thumbnail(path):
    with Image.open(path) as original:
        thumb = ImageOps.contain(original.convert("RGB"), (250, 280))
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render(directory, results, fake, terra, queries, *, ranking=None, title=None):
    if title is None:
        title = (
            "Seis consultas en StyleOS" if queries == QUERIES else "Consulta en StyleOS"
        )
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    parts = [
        """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Seis consultas en StyleOS</title>
<style>
*{box-sizing:border-box}body{margin:2rem auto;max-width:1350px;padding:0 1rem;color:#212823;background:#f6f4ed;font:16px/1.4 system-ui}
h1,h2{font-family:Georgia,serif}nav{display:flex;gap:.8rem 1.2rem;flex-wrap:wrap;padding-bottom:1.2rem}
a{color:#28533e}section{border-top:1px solid #aaa;padding:1rem 0 2rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(145px,100%),1fr));gap:.6rem}
figure{margin:0;background:white;padding:.5rem;overflow-wrap:anywhere}img{display:block;width:100%;height:170px;object-fit:contain}
figcaption{font-size:.85rem}small{color:#535a54}
</style><main><h1>Seis consultas en StyleOS</h1>"""
    ]
    parts[0] = parts[0].replace("Seis consultas en StyleOS", escape(title))
    label = ("Simulación · " if fake else "") + (
        "Terra bajo" if terra else "Dame ideas · Bonsai"
    )
    if ranking:
        label += f" · {ranking}"
    parts.append(f"<p>{label}</p>")
    parts.append(
        '<nav aria-label="Consultas">'
        + " ".join(f'<a href="#c{i}">{escape(q)}</a>' for i, q in enumerate(queries, 1))
        + "</nav>"
    )
    for i, query in enumerate(queries, 1):
        parts.append(f'<section id="c{i}"><h2>{escape(query)}</h2>')
        result = results.get(query, {})
        if "products" not in result:
            parts.append(f"<p>{escape(result.get('error', 'Pendiente'))}</p></section>")
            continue
        if ranking and "plan" in result:
            plan = result["plan"]
            items = "".join(
                f"<li>{escape(search['description'])}</li>"
                for search in plan["searches"]
            )
            parts.append(
                f"<details><summary>Ver el plan de búsqueda</summary><p>{escape(plan['interpretation'])}</p><ul>{items}</ul></details>"
            )
        parts.append('<div class="grid">')
        for rank, product in enumerate(result["products"], 1):
            text = escape(f"{rank}. {product['name']}")
            image = thumbnail(photos / f"{product['id']}.jpg")
            details = escape(f"{product['type']} · {product['color']}")
            parts.append(
                f'<figure><img src="data:image/jpeg;base64,{image}" alt="{text}"><figcaption>{text}<br><small>{details}</small></figcaption></figure>'
            )
        parts.append("</div></section>")
    parts.append("</main></html>")
    gallery = directory / "review.html"
    temp = directory / "review.tmp"
    temp.write_text("\n".join(parts))
    temp.replace(gallery)


def terra_results(directory, fake, queries, *, prompt=PROMPT):
    config = replace(CONFIG, max_calls=6, max_total_usd=0.10)
    catalog = demo.catalog()
    vocabulary = sorted({p["product_type_name"] for p in catalog.values()})
    requests = {
        str(i): payload_for(config, q, prompt, vocabulary, web=False)
        for i, q in enumerate(queries, 1)
    }
    reserved = sum(reservation(config, request) for request in requests.values())
    if reserved > config.max_total_usd:
        raise ValueError("Requests exceed budget")
    print(f"{len(requests)} requests reserve USD {reserved:.5f}", flush=True)
    manifest = {"requests": requests, "vocabulary": vocabulary}
    ledger = StylistLedger(
        directory, config, transport=fake_transport if fake else None
    )
    os.environ.pop("OPENAI_API_KEY", None)

    def search(query):
        case = str(queries.index(query) + 1)
        row = {"mode": "ideas", "query": query}
        with experiment.model_lock():
            decision = provider_result(ledger, {"id": case}, manifest)
            if "plan" not in decision:
                return decision | {
                    "error": decision.get(
                        "error", decision.get("question", "Sin prendas")
                    )
                }
            target = directory / case
            target.mkdir(exist_ok=True)
            ids, _, _ = experiment.rank_isolated(target, row, decision["plan"], fake)
        return decision | {"products": gallery_products(catalog, ids)}

    return search


def gallery_products(catalog, ids):
    return [
        {
            "id": catalog[i]["article_id"],
            "name": catalog[i]["product_name"],
            "type": catalog[i]["product_type_name"],
            "color": catalog[i]["colour_group_name"],
        }
        for i in ids
    ]


def repaired_results(directory, queries, results, *, recall=False):
    catalog = demo.catalog()
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    ranker = (
        CatalogRecallRanker(matrices, catalog)
        if recall
        else CatalogScopeRanker(matrices, catalog)
    )
    updated = dict(results)
    for index, query in enumerate(queries, 1):
        original = results[query]
        if "products" not in original:
            continue
        target = directory / str(index)
        searches = original["plan"]["searches"]
        if json.loads((target / "texts.json").read_text()) != [
            s["description"] for s in searches
        ]:
            raise ValueError(f"Saved descriptions differ for {query}")
        ids = ["hm:" + row["id"] for row in original["products"]]
        vectors = np.load(target / "vectors.npy", allow_pickle=False)
        if demo.rank_branches(matrices, catalog, searches, vectors) != ids:
            raise ValueError(f"Saved baseline differs for {query}")
        ranked = ranker.repair(ids, searches, vectors)
        updated[query] = original | {
            "products": gallery_products(catalog, ranked),
            "ranking": "catalog-recall-r22" if recall else "catalog-scope-r20",
            "baseline_seconds": original.get("seconds"),
        }
        updated[query].pop("seconds", None)
    return updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Rebuild HTML from saved results without inference",
    )
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--terra", action="store_true")
    ranking = parser.add_mutually_exclusive_group()
    ranking.add_argument(
        "--catalog-scope",
        action="store_true",
        help="Render R20 in a separate gallery using the saved Terra vectors",
    )
    ranking.add_argument(
        "--catalog-recall",
        action="store_true",
        help="Recover products where a requested color is missing from the plan's types",
    )
    ranking.add_argument(
        "--typed-only",
        action="store_true",
        help="Use the original typed ranking for a free-form Terra query",
    )
    parser.add_argument("--query", help="Run a free-form query in a separate gallery")
    args = parser.parse_args()
    if (args.catalog_scope or args.catalog_recall) and not args.terra:
        parser.error("Catalogue rankers require --terra for saved branch vectors")
    queries = QUERIES
    if args.query is not None:
        try:
            _, query = demo.validate_request({"mode": "ideas", "query": args.query})
        except ValueError as error:
            parser.error(str(error))
        queries = (query,)
        if args.terra and not (args.catalog_scope or args.typed_only):
            args.catalog_recall = True
    directory = (
        demo.ROOT
        / "data/derived/evaluation/owner-queries-r19"
        / ("fake" if args.fake else "official")
    )
    if args.terra:
        directory = directory.with_name(directory.name + "-terra")
    if args.query is not None:
        directory = directory / "free" / hashlib.sha256(query.encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "gallery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(directory, queries, args)


def run(directory, queries, args, *, prompt=PROMPT):
    path = directory / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    if args.render_only and set(results) != set(queries):
        raise SystemExit("Missing saved query results for this gallery")
    pending = [
        q
        for q in queries
        if not args.render_only
        and not ("products" in results.get(q, {}) or "question" in results.get(q, {}))
    ]
    search = (
        terra_results(directory, args.fake, queries, prompt=prompt)
        if pending and args.terra
        else None
    )
    for query in pending:
        start = time.monotonic()
        try:
            result = (
                search(query)
                if search
                else demo.search_request("ideas", query, args.fake)
            )
        except (OSError, RuntimeError, ValueError) as error:
            result = {"error": str(error)}
        result["seconds"] = time.monotonic() - start
        results[query] = result
        write_json(path, results)
        print(
            query,
            len(result["products"]) if "products" in result else result["error"],
            flush=True,
        )
    recall = getattr(args, "catalog_recall", False)
    ranking = None
    if args.catalog_scope or recall:
        results = repaired_results(directory, queries, results, recall=recall)
        if recall:
            directory = directory / "catalog-recall-r22"
            ranking = "Recuperación de artículos por tipo y color (R22)"
        else:
            directory = directory / "catalog-scope-r20"
            ranking = "Revisión de categorías del catálogo (R20)"
        directory.mkdir(exist_ok=True)
        write_json(directory / "results.json", results)
    render(directory, results, args.fake, args.terra, queries, ranking=ranking)
    print(directory / "review.html", flush=True)


if __name__ == "__main__":
    main()
