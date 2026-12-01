"""Export the two local R16 comparison arms after masked judgments are sealed."""

import argparse
import base64
import html
import io
from pathlib import Path

from PIL import Image, ImageOps
from run_reference_fidelity import QUERIES, demo, digest, read

LABELS = {"B": "Bonsai", "C": "Descripción documentada"}


def main(directory, *, terra=False):
    seal = read(directory / "votes-seal.json")
    review = read(directory / "review.json")
    for file, expected in (
        ("assistant-votes.json", seal["votes_sha256"]),
        ("review.json", seal["review_sha256"]),
        ("review-key.json", review["assignment_sha256"]),
        ("rankings.json", review["rankings_sha256"]),
    ):
        if digest(directory / file) != expected:
            raise ValueError("changed review input: " + file)
    ranks = read(directory / "rankings.json")
    rows = read(QUERIES)
    cat = demo.catalog()
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    parts = [
        '<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fidelidad de las referencias · StyleOS</title>',
        "<style>*{box-sizing:border-box}body{font:16px/1.5 system-ui;color:#242424;margin:2vw auto;padding:1rem;max-width:1500px}h1,h2{font-family:Georgia,serif;line-height:1.2}.pair{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.4rem}figure{margin:0}img{display:block;width:100%;height:130px;object-fit:contain}figcaption{font-size:.78rem}section{border-top:1px solid #ccc;padding:1rem 0} @media(max-width:850px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}} @media(max-width:480px){.pair{gap:.5rem}img{height:85px}}</style>",
        "<main><h1>Fidelidad de las referencias</h1><p>Izquierda: búsquedas propuestas por Bonsai. Derecha: prendas descritas en fuentes y seleccionadas por el asistente. Ambos usan el mismo ranking por prenda. El caso de la sala calurosa conserva la búsqueda habitual en ambas columnas.</p>",
    ]
    labels = LABELS
    if terra:
        labels = {"A": "Bonsai", "B": "Terra", "C": "Fuente documentada"}
        parts[-1] = (
            "<style>.pair{grid-template-columns:repeat(3,minmax(0,1fr))}"
            ".grid{grid-template-columns:repeat(2,minmax(0,1fr))}"
            "@media(max-width:650px){.pair{grid-template-columns:1fr}}</style>"
            "<main><h1>Terra frente a Bonsai y fuentes documentadas</h1>"
            "<p>En cada consulta aparecen primero Bonsai, después Terra sin web y por último "
            "la interpretación de las fuentes. La consulta de la sala calurosa reproduce el "
            "mismo control en las tres columnas.</p>"
        )
    for row in rows:
        parts.append(f'<section><h2>{html.escape(row["query"])}</h2><div class="pair">')
        for arm, label in labels.items():
            parts.append(f"<div><h3>{label}</h3>")
            ids = ranks[row["id"]][arm]
            if not ids:
                parts.append("<p>Sin evidencia suficiente para mostrar prendas.</p>")
            parts.append('<div class="grid">')
            for identifier in ids:
                item = cat[identifier]
                with Image.open(photos / (item["article_id"] + ".jpg")) as picture:
                    thumb = ImageOps.contain(picture.convert("RGB"), (240, 270))
                stream = io.BytesIO()
                thumb.save(stream, format="JPEG", quality=85)
                data = base64.b64encode(stream.getvalue()).decode()
                caption = html.escape(
                    item["product_name"] + " · " + item["colour_group_name"]
                )
                parts.append(
                    f'<figure><img src="data:image/jpeg;base64,{data}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
                )
            parts.append("</div></div>")
        parts.append("</div></section>")
    parts.append("</main></html>")
    (directory / "review.html").write_text("\n".join(parts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--terra", action="store_true")
    args = cli.parse_args()
    main(args.directory, terra=args.terra)
