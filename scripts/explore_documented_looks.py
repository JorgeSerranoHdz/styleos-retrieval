"""Rank the inventory for documented appearances and export an offline explorer."""

import argparse
import base64
import hashlib
import html
import io
import json
import time
from pathlib import Path

import numpy as np
import serve_retrieval as demo
from PIL import Image, ImageDraw, ImageFont, ImageOps
from publisher_wardrobes import BASE, wardrobe
from run_oracle_ceiling import interleave
from run_query_expansion import write_json


def rank(directory, source, fake, replay):
    events = json.loads(source.read_text())
    rows = [r for r in events["cases"] if r["status"] == "available"]
    for row in rows:
        body = (source.parent / row["artifact"]).read_bytes()
        if hashlib.sha256(body).hexdigest() != row["sha256"] or wardrobe(body) != (
            row["vitals"],
            row["lines"],
        ):
            raise ValueError("editorial wardrobe differs from original snapshot")
    texts = list(dict.fromkeys(t for r in rows for t in r["lines"][:6]))
    if not 0 < len(texts) <= 120:
        raise ValueError("empty wardrobe or vector budget exceeded")
    manifest = {
        "fake": fake,
        "events_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "demo": demo.protocol(),
        "texts": texts,
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("different experiment saved")
    write_json(path, manifest)
    start = time.monotonic()
    if replay:
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    else:
        if fake:
            adapter = demo.DeterministicFakeEncoder()
        else:
            from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

            demo.require_memory_headroom(8)
            adapter = Qwen3VLEmbeddingAdapter(
                demo.load_encoder_config(demo.ENCODER),
                batch_size=1,
                project_root=demo.ROOT,
                visual_token_budget=256,
            )
        vectors = np.asarray(
            demo.validate_embedding_batch(adapter.encode_queries(texts), len(texts)),
            dtype=np.float32,
        )
        np.save(directory / "vectors.npy", vectors)
        write_json(
            directory / "encoder-runtime.json",
            {"seconds": time.monotonic() - start, "queries": len(texts)},
        )
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    by_text = {
        t: demo.rank_direct(matrices, v) for t, v in zip(texts, vectors, strict=True)
    }
    result = []
    for r in rows:
        branches = [by_text[t] for t in r["lines"][:6]]
        result.append(
            {
                "event": r["event"],
                "subject": r["subject"],
                "url": r["url"],
                "vitals": r["vitals"],
                "branches": dict(zip(r["lines"][:6], branches, strict=True)),
                "ids": interleave(branches),
            }
        )
    path = directory / "rankings.json"
    if replay:
        if json.loads(path.read_text()) != result:
            raise ValueError("rankings do not replay")
    else:
        write_json(path, result)
    print(len(result), "appearances;", len(texts), "vectors")


def render(directory):
    rows = json.loads((directory / "rankings.json").read_text())
    products = demo.catalog()
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    panels = directory / "sheets"
    panels.mkdir(exist_ok=True)
    cards = []
    for n, row in enumerate(rows, 1):
        canvas = Image.new("RGB", (1050, 485), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), row["event"], fill="black", font=font)
        articles = []
        for i, identifier in enumerate(row["ids"]):
            p = products[identifier]
            with Image.open(photos / (p["article_id"] + ".jpg")) as original:
                photo = ImageOps.contain(original.convert("RGB"), (192, 175))
            x, y = (i % 5) * 210, 40 + (i // 5) * 215
            canvas.paste(photo, (x + (210 - photo.width) // 2, y))
            label = p["product_type_name"] + " · " + p["colour_group_name"]
            draw.text((x + 8, y + 180), label, fill="black", font=font)
            stream = io.BytesIO()
            photo.save(stream, format="JPEG", quality=88)
            data = base64.b64encode(stream.getvalue()).decode()
            articles.append(
                f'<figure><img width="{photo.width}" height="{photo.height}" alt="{html.escape(label)}" src="data:image/jpeg;base64,{data}"><figcaption>{html.escape(label)}</figcaption></figure>'
            )
        canvas.save(panels / f"event-{n:02}.jpg", quality=92)
        title = html.escape(row["event"])
        event_context = " · ".join(html.escape(v) for v in row["vitals"][:2])
        cards.append(
            f'<details data-event="{title} {event_context}"><summary>{title}</summary><p>{event_context}</p><div class="products">{"".join(articles)}</div><p><a href="{html.escape(row["url"])}">Ver la aparición documentada en BAMF Style</a></p></details>'
        )
    (directory / "explorer.html").write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Apariciones documentadas · StyleOS</title>'
        "<style>body{font:17px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#202522}h1{font-family:Georgia,serif}summary{cursor:pointer;font-weight:600}details{border-top:1px solid #ccc;padding:1rem 0}input{font:inherit;width:min(100%,32rem);padding:.5rem}figure{margin:0;text-align:center}img{max-width:100%;height:auto}figcaption{font-size:.85rem}.products{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1rem}</style>"
        "<main><h1>Apariciones documentadas</h1><p>Elige una ocasión para explorar prendas de H&amp;M parecidas a las que describe la fuente.</p>"
        '<label>Buscar persona, lugar o año<br><input id="query" type="search"></label><p id="status" aria-live="polite"></p>'
        + "".join(cards)
        + '</main><script>const q=document.querySelector("#query"), cards=[...document.querySelectorAll("details")];function filter(){const terms=q.value.toLowerCase().trim().split(/\\s+/);let n=0;for(const card of cards){card.hidden=!terms.every(t=>card.dataset.event.toLowerCase().includes(t));if(!card.hidden)n++}document.querySelector("#status").textContent=n+" apariciones disponibles"}q.addEventListener("input",filter);filter();</script></html>'
    )
    print("saved", directory / "explorer.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rank", "replay", "render"))
    parser.add_argument("--events", type=Path, default=BASE / "events.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    if args.action == "render":
        render(args.output)
    else:
        with demo.model_lock():
            rank(args.output, args.events, args.fake, args.action == "replay")
