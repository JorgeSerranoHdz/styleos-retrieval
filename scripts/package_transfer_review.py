"""Make a self-contained viewing copy of a frozen blind review, retaining its batch."""

import argparse
import base64
import hashlib
import html
import io
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageOps


def inline_photo(path: Path) -> str:
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
        photo.thumbnail((720, 720), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        photo.save(buffer, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def package(directory: Path) -> Path:
    page = (directory / "review.html").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["artifacts"]["review.html"]
        != "sha256:" + hashlib.sha256(page).hexdigest()
    ):
        raise ValueError("review page does not match its frozen manifest")
    source = page.decode("utf-8")
    prefix = "const data = "
    offset = source.index(prefix) + len(prefix)
    data, length = json.JSONDecoder().raw_decode(source[offset:])
    if data["batch"] != manifest["batch"]:
        raise ValueError("unexpected review batch")
    photos = {}
    fallback = [
        "<noscript><p>Para guardar tu valoración, abre este HTML en un navegador con JavaScript.</p>"
    ]
    for query in data["queries"]:
        fallback.append(
            f"<details open><summary>{html.escape(query['text'])}</summary><main>"
        )
        for side, label in (("left", "Izquierda"), ("right", "Derecha")):
            fallback.append(f"<section><h3>{label}</h3>")
            for product in query[side]:
                path = (directory / product["image"]).resolve()
                if path not in photos:
                    photos[path] = inline_photo(path)
                product["image"] = photos[path]
                name = html.escape(product["name"])
                fallback.append(
                    f'<article><img src="{photos[path]}" alt="{name}"><strong>{name}</strong></article>'
                )
            fallback.append("</section>")
        fallback.append("</main></details>")
    fallback.append("</noscript>")
    embedded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    result = source[:offset] + embedded + source[offset + length :]
    result = result.replace("<script>", "".join(fallback) + "\n<script>", 1)
    target = directory / "review-portable.html"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, delete=False
    ) as f:
        f.write(result)
    Path(f.name).replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(package(parser.parse_args().directory))
