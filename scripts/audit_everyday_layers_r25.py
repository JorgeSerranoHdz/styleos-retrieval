"""Trace the visible leaders of each saved R24 search branch."""

from html import escape

import numpy as np
from catalog_recall_ranker import CatalogRecallRanker
from run_everyday_demo_r24 import BASE, SPEC, demo, read
from run_owner_query_gallery import thumbnail
from run_query_expansion import write_json

RUN = BASE / "official"
OUT = BASE.parent / "everyday-layers-r25"
JUDGMENTS = demo.ROOT / "docs/audit/everyday-layers-r25-judgments.json"


def trace():
    cases = read(SPEC)
    all_results = read(RUN / "results.json")
    diagnostics = read(RUN / "branch-diagnostics.json")
    catalogue = demo.catalog()
    job = demo.load_embedding_job_config(demo.JOB)
    matrices = demo.official_products(job)
    ranker = CatalogRecallRanker(matrices, catalogue)
    rows = []
    for idx, case in enumerate(cases):
        out = all_results[case["query"]]
        case_dir = RUN / f"batch-{idx // 6 + 1}" / str(idx % 6 + 1)
        vectors = np.load(case_dir / "vectors.npy", allow_pickle=False)
        plan = out["plan"]
        searches = plan["searches"]
        if [s["description"] for s in searches] != read(case_dir / "texts.json"):
            raise ValueError(f"Different search descriptions in {case['id']}")
        typed = demo.rank_branches(matrices, catalogue, searches, vectors)
        ids = ranker.repair(typed, searches, vectors)
        if ids != ["hm:" + p["id"] for p in out["products"]]:
            raise ValueError(f"Could not reproduce result for {case['id']}")
        # Attribute candidates to their individual branch pool. The feed can
        # share an article across branches and change a branch's visible order.
        branches = []
        for search, vector, diag in zip(
            searches, vectors, diagnostics[case["id"]], strict=True
        ):
            branch = demo.rank_branches(matrices, catalogue, [search], [vector])
            candidates = ranker.repair(branch, [search], [vector])
            if candidates != diag["r22"]:
                raise ValueError(f"Could not reproduce branch for {case['id']}")
            matches = [i for i in ids if i in candidates]
            branches.append(
                {
                    "description": search["description"],
                    "types": search["types"],
                    "typed": branch,
                    "candidates": candidates,
                    "visible": [{"id": i, "rank": ids.index(i) + 1} for i in matches],
                }
            )
        rows.append(
            case | {"interpretation": plan["interpretation"], "branches": branches}
        )
    return rows, catalogue, job.resolve_paths(demo.ROOT)["image_dir"]


def render(rows, catalogue, photos, judgments):
    html = [
        """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Auditoría por capas de StyleOS</title>
<style>
*{box-sizing:border-box}body{max-width:1120px;margin:2rem auto;padding:0 1rem;font:16px/1.55 system-ui;color:#253028}
h1,h2{font-family:Georgia,serif}section{border-top:1px solid #bbb;padding:1rem 0 2rem}
article{display:grid;grid-template-columns:minmax(130px,175px) 1fr;gap:1.2rem;border-top:1px solid #ddd;padding:1rem 0}
img{display:block;width:100%;height:190px;object-fit:contain;background:#f7f7f4}h3,p{margin:.1rem 0 .55rem}
nav{display:flex;gap:.4rem 1rem;flex-wrap:wrap;margin-bottom:1rem}small{color:#424e48}
@media(max-width:540px){article{grid-template-columns:1fr}img{width:150px}}
</style><main><h1>De la consulta al plan y a la prenda</h1>
<p>La foto de cada rama es la primera que apareció en la lista final entre sus candidatos. Cada ficha conserva el texto que recibió el buscador.</p>"""
    ]
    links = " ".join(
        f'<a href="#{escape(row["id"])}">{escape(row["id"].replace("-", " ").title())}</a>'
        for row in rows
    )
    html.append(f"<nav aria-label='Consultas'>{links}</nav>")
    for row in rows:
        case = row["id"]
        verdict = judgments.get(case, {})
        html.append(f'<section id="{escape(case)}"><h2>{escape(row["query"])}</h2>')
        html.append(f"<p>{escape(row['interpretation'])}</p>")
        if verdict:
            html.append(
                f"<p><strong>Evaluación del plan.</strong> {escape(verdict['plan'])}</p>"
            )
        for idx, branch in enumerate(row["branches"]):
            html.append("<article>")
            visible = branch["visible"]
            if visible:
                lead = visible[0]
                product = catalogue[lead["id"]]
                name = escape(product["product_name"])
                photo = thumbnail(photos / (product["article_id"] + ".jpg"))
                html.append(
                    f'<img src="data:image/jpeg;base64,{photo}" alt="{name}"><div>'
                )
                html.append(f"<h3>{name} · Puesto {lead['rank']}</h3>")
                html.append(
                    f"<p><small>{escape(lead['id'])} · {escape(product['product_type_name'])} · {escape(product['colour_group_name'])}</small></p>"
                )
            else:
                html.append("<small>Rama sin artículo visible</small><div>")
            html.append(f"<p><strong>{escape(branch['description'])}</strong></p>")
            if verdict:
                label, note = verdict["branches"][idx]
                html.append(f"<p>{escape(label)} · {escape(note)}</p>")
            if visible and product.get("detail_description"):
                html.append(
                    f"<details><summary>Ficha de H&amp;M</summary>{escape(product['detail_description'])}</details>"
                )
            html.append("</div></article>")
        html.append("</section>")
    html.append("</main>")
    (OUT / "review.html").write_text("\n".join(html), encoding="utf-8")


def main():
    rows, catalogue, photos = trace()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "trace.json", rows)
    judgments = read(JUDGMENTS) if JUDGMENTS.exists() else {}
    if judgments:
        if set(judgments) != {row["id"] for row in rows}:
            raise ValueError("Judgments must cover every R24 case")
        for row in rows:
            if len(judgments[row["id"]]["branches"]) != len(row["branches"]):
                raise ValueError(f"Judgments do not match branches in {row['id']}")
    render(rows, catalogue, photos, judgments)
    print(OUT / "review.html")


if __name__ == "__main__":
    main()
