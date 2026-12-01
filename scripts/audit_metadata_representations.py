"""Build a deterministic human audit page for metadata document candidates.

This script does not load Qwen or create embeddings.  It makes the source record
and each candidate text document inspectable before the text-only retrieval pilot.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from styleos.catalog.contracts import CanonicalProduct

_SOURCE_FIELDS: tuple[tuple[str, str], ...] = (
    ("Product name", "product_name"),
    ("Product type", "product_type_name"),
    ("Product group", "product_group_name"),
    ("Color", "colour_group_name"),
    ("Perceived color", "perceived_colour_value_name"),
    ("Master color", "perceived_colour_master_name"),
    ("Pattern or appearance", "graphical_appearance_name"),
    ("Department", "department_name"),
    ("Section", "section_name"),
    ("Garment group", "garment_group_name"),
    ("Description", "detail_description"),
)


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.catalog.contracts import CanonicalProduct
    from styleos.catalog.metadata import METADATA_VARIANTS, render_metadata_variant

    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--retrieval-set", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=24)
    args = parser.parse_args()
    if args.sample_size < 3:
        raise ValueError("sample-size must be at least 3")

    products = tuple(
        CanonicalProduct(**json.loads(line))
        for line in args.catalog.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    admitted_ids = _load_admitted_ids(args.retrieval_set)
    products_by_id = {product.canonical_id: product for product in products}
    if not admitted_ids <= products_by_id.keys():
        raise ValueError("retrieval set references products absent from catalog")

    admitted_products: list[CanonicalProduct] = [
        products_by_id[canonical_id] for canonical_id in admitted_ids
    ]
    sample = _select_stratified_sample(admitted_products, args.sample_size)
    rows = []
    for product in sample:
        documents = {
            variant: asdict(render_metadata_variant(product, variant))
            for variant in METADATA_VARIANTS
        }
        rows.append(
            {
                "canonical_id": product.canonical_id,
                "article_id": product.article_id,
                "source_metadata": {
                    label: getattr(product, field) for label, field in _SOURCE_FIELDS
                },
                "candidate_documents": documents,
            }
        )
    sample_content = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    manifest = {
        "schema_version": "1",
        "artifact_kind": "metadata_representation_audit",
        "purpose": (
            "Human inspection of source fidelity and information selection before "
            "any text encoder execution. This is not a retrieval evaluation."
        ),
        "sample_size": len(rows),
        "population_size": len(admitted_ids),
        "selection": {
            "method": "deterministic round-robin across product groups, then stable hash fill",
            "strata": "product_group_name",
            "sample_size_requested": args.sample_size,
        },
        "variants": list(METADATA_VARIANTS),
        "excluded_from_all_candidates": [
            "department_name",
            "article_id",
            "product_code",
            "numeric taxonomy codes",
            "index_name",
            "index_group_name",
            "image reference",
            "checksums",
        ],
        "artifacts": {"sample.json": _checksum(sample_content)},
    }
    manifest_content = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _atomic_write(output / "sample.json", sample_content)
    _atomic_write(output / "audit-manifest.json", manifest_content)
    _atomic_write(output / "inspection.html", _render_html(rows, manifest))
    print(
        json.dumps(
            {"sample_size": len(rows), "output_dir": str(output)}, sort_keys=True
        )
    )
    return 0


def _load_admitted_ids(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != "1"
        or payload.get("set_kind") != "retrieval_admitted_products"
        or not isinstance(payload.get("canonical_ids"), list)
        or not all(isinstance(value, str) for value in payload["canonical_ids"])
    ):
        raise ValueError("retrieval set is malformed")
    return set(payload["canonical_ids"])


def _select_stratified_sample(
    products: list[CanonicalProduct], sample_size: int
) -> list[CanonicalProduct]:
    """Cover every product group before filling by a stable content-independent hash."""

    groups: dict[str, list[CanonicalProduct]] = {}
    for product in products:
        group = product.product_group_name or "(missing product group)"
        groups.setdefault(group, []).append(product)
    for items in groups.values():
        items.sort(key=_stable_order)

    selected: list[CanonicalProduct] = []
    position = 0
    ordered_groups = sorted(groups)
    while len(selected) < sample_size:
        added = False
        for group in ordered_groups:
            if position < len(groups[group]):
                selected.append(groups[group][position])
                added = True
                if len(selected) == sample_size:
                    return selected
        if not added:
            break
        position += 1
    return selected


def _stable_order(product: CanonicalProduct) -> str:
    return hashlib.sha256(product.canonical_id.encode("utf-8")).hexdigest()


def _render_html(rows: list[dict[str, object]], manifest: dict[str, object]) -> str:
    cards = []
    for row in rows:
        source_rows = "".join(
            f"<tr><th>{html.escape(str(label))}</th><td>{html.escape(str(value or '—'))}</td></tr>"
            for label, value in row["source_metadata"].items()  # type: ignore[union-attr]
        )
        documents = row["candidate_documents"]
        document_cards = "".join(
            '<section class="document"><h3>'
            + html.escape(_variant_label(variant))
            + "</h3><pre>"
            + html.escape(str(document["document"]))
            + '</pre><p class="fields">Campos usados: '
            + html.escape(", ".join(str(field) for field in document["fields_used"]))
            + "</p></section>"
            for variant, document in documents.items()  # type: ignore[union-attr]
        )
        cards.append(
            f"<article><h2>{html.escape(str(row['canonical_id']))}</h2>"
            f'<div class="grid"><section><h3>Metadatos fuente</h3><table>{source_rows}</table></section>'
            f'<div class="documents">{document_cards}</div></div></article>'
        )
    return f"""<!doctype html>
<html lang=\"es\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">
<title>StyleOS · auditoría de representación textual</title><style>
:root {{font-family:ui-sans-serif,system-ui,sans-serif;color:#191918;background:#f5f5f2}} body {{margin:0}}
main {{max-width:1360px;margin:auto;padding:32px 22px 64px}} h1 {{margin:0 0 8px}} .muted {{color:#61615c;max-width:950px;line-height:1.45}}
article {{background:#fff;margin-top:22px;padding:22px;border-radius:16px;box-shadow:0 4px 20px #0000000c}} h2 {{font-size:18px;margin:0 0 16px}}
h3 {{font-size:15px;margin:0 0 10px}} .grid {{display:grid;grid-template-columns:minmax(250px,0.8fr) 2fr;gap:22px}}
table {{border-collapse:collapse;width:100%;font-size:13px}} th,td {{border-bottom:1px solid #e5e5df;padding:7px;text-align:left;vertical-align:top}} th {{width:42%;color:#5c5c57}}
.documents {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}} .document {{background:#fafaf8;border:1px solid #e7e7e1;border-radius:10px;padding:14px}}
pre {{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.45 ui-monospace,SFMono-Regular,monospace;margin:0}} .fields {{font-size:11px;color:#66665f;margin:12px 0 0}}
@media(max-width:900px) {{.grid {{grid-template-columns:1fr}} .documents {{grid-template-columns:1fr}}}}
</style></head><body><main><h1>Auditoría de documentos de metadatos</h1>
<p class=\"muted\">Esta página no evalúa retrieval ni ejecuta Qwen. Sirve para comprobar que los tres textos candidatos conservan información fuente útil, excluyen ruido conocido y no inventan etiquetas culturales. Muestra {manifest["sample_size"]} artículos del catálogo admitido, seleccionados de forma reproducible con cobertura por grupo de producto.</p>
{"".join(cards)}</main></body></html>"""


def _variant_label(variant: str) -> str:
    return {
        "source_complete": "A · fuente completa seleccionada",
        "compact_core": "B · núcleo descriptivo",
        "compact_context": "C · núcleo con contexto fuente",
    }[variant]


def _checksum(content: str) -> str:
    return f"sha256:{hashlib.sha256(content.encode('utf-8')).hexdigest()}"


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(_main())
