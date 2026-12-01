"""Inspect same-vector catalogue alternatives for observed R24 misses."""

import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from run_everyday_demo_r24 import BASE, SPEC, demo, read
from run_query_expansion import write_json

PROBES = (
    ("malasana", 0, r"\b(?:overshirt|shirt jacket)\b", ("Shirt", "Jacket")),
    ("skater", 1, r"\b(?:loose|relaxed|wide|baggy)[ -](?:fit|legs?)\b", ("Trousers",)),
    (
        "lluvia",
        2,
        r"\b(?:waterproof|water[ -]repellent|water[ -]resistant)\b",
        ("Boots",),
    ),
)


def main():
    root = BASE / "official"
    rows = {row["id"]: i for i, row in enumerate(read(SPEC))}
    branches = read(root / "branch-diagnostics.json")
    job = demo.load_embedding_job_config(demo.JOB)
    matrices = demo.official_products(job)
    catalogue = demo.catalog()
    ids = matrices.canonical_ids
    types = [catalogue[item]["product_type_name"] for item in ids]
    details = [catalogue[item]["detail_description"] or "" for item in ids]
    photos = job.resolve_paths(demo.ROOT)["image_dir"]
    summary = []
    image = Image.new("RGB", (900, 210 * len(PROBES)), "white")
    draw = ImageDraw.Draw(image)
    for pos, (case, branch, pattern, kinds) in enumerate(PROBES):
        y = pos * 210
        index = rows[case]
        vector_dir = root / f"batch-{index // 6 + 1}" / str(index % 6 + 1)
        vector = np.load(vector_dir / "vectors.npy", allow_pickle=False)[branch]
        mask = np.array(
            [
                bool(re.search(pattern, text, re.IGNORECASE)) and kind in kinds
                for text, kind in zip(details, types, strict=True)
            ]
        )
        hits = demo.search_product_types(
            identifiers=ids,
            product_types=types,
            allowed_types=kinds,
            eligibility=mask,
            query=vector,
            image=matrices.image,
            text=matrices.text,
            limit=4,
        )
        r22 = branches[case][branch]["r22"][0]
        alternatives = [hit.canonical_id for hit in hits]
        summary.append(
            {
                "case": case,
                "branch": branch,
                "baseline": r22,
                "candidates": int(mask.sum()),
                "alternatives": alternatives,
            }
        )
        for col, item in enumerate([r22, *alternatives]):
            x = col * 180
            with Image.open(photos / (item.removeprefix("hm:") + ".jpg")) as original:
                thumb = ImageOps.contain(original.convert("RGB"), (174, 170))
            image.paste(thumb, (x + (180 - thumb.width) // 2, y + 20))
            label = "actual" if col == 0 else "sondeo"
            draw.text((x + 6, y + 4), f"{case} / {label}", fill="black")
            draw.text((x + 6, y + 193), item, fill="black")
        if not alternatives:
            draw.text(
                (184, y + 94),
                "Sin coincidencia textual de estanqueidad en Boots.",
                fill="black",
            )
    image.save(root / "catalogue-probes.jpg", quality=93)
    write_json(root / "catalogue-probes.json", summary)


if __name__ == "__main__":
    main()
