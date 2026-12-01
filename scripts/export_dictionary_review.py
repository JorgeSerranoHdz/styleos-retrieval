"""Export the sealed local style comparison as one self-contained HTML review."""

import argparse
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image
from review_dictionary_planning import sha


def export(directory, output):
    panels = json.loads((directory / "panels.json").read_text())
    key_file = directory / "pair-key.json"
    seal = json.loads((directory / "votes-seal.json").read_text())
    if (
        sha(directory / "votes.json") != seal["votes_sha256"]
        or sha(directory / "panels.json") != seal["panels_sha256"]
        or sha(key_file) != panels["key_sha256"]
        or sha(directory / "rankings.json") != panels["rankings_sha256"]
    ):
        raise ValueError("sealed comparison has changed")
    key = json.loads(key_file.read_text())
    votes = json.loads((directory / "votes.json").read_text())["cases"]
    inputs = json.loads((directory / "inputs.json").read_text())
    if inputs["fake"]:
        title = "Simulación del comparador"
    else:
        title = "Auditoría local de estilos"
    sections = []
    bypassed = []
    for row in inputs["rows"]:
        q = html.escape(row["query"])
        identifier = row["id"]
        if not row["background"]:
            bypassed.append("<li>" + q + "</li>")
            continue
        path = directory / "sheets" / (identifier + ".jpg")
        if sha(path) != panels["photos"][identifier]:
            raise ValueError("sealed image changed")
        blob = path.read_bytes()
        with Image.open(io.BytesIO(blob)) as image:
            image.verify()
        context_side = "X" if key[identifier] == "B" else "Y"
        vote = votes[identifier]
        decision = (
            "Empate"
            if vote["vote"] == "tie"
            else (
                "Preferencia "
                + ("clara" if vote["strength"] == "clear" else "leve")
                + " por "
                + vote["vote"]
            )
        )
        encoded = base64.b64encode(blob).decode("ascii")
        sections.append(
            f"<section><h2>{q}</h2><p>El grupo {context_side} recibió la entrada "
            f"«{html.escape(row['background']['title'])}». {decision}.</p>"
            f'<img alt="Dos grupos de diez productos para {q}" src="data:image/jpeg;base64,{encoded}"></section>'
        )
    output.write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>body{{font:17px system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#242421}}"
        "img{max-width:100%;height:auto}section{border-top:1px solid #aaa;margin-top:2rem}p,li{line-height:1.45}</style>"
        f"<main><h1>{title}</h1><p>Ambos grupos usan Bonsai y el mismo catálogo H&amp;M. "
        "Uno recibió la consulta original. El otro recibió también texto de un diccionario local. "
        "X aparece arriba e Y abajo. El asistente valoró las fotos antes de revelar la asignación.</p>"
        + "".join(sections)
        + "<h2>Consultas que conservaron el feed original</h2><ul>"
        + "".join(bypassed)
        + "</ul></main></html>"
    )
    print(len(sections), "embedded photo panels;", len(bypassed), "unchanged requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.directory, args.output)
