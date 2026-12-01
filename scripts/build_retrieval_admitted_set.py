"""Build the use-case-admitted subset without altering canonical source artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.catalog.admission import (
        apply_retrieval_admission,
        load_retrieval_admission_policy,
    )
    from styleos.catalog.contracts import CanonicalProduct

    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()

    policy = load_retrieval_admission_policy(args.policy)
    paths = policy.resolve_paths(root)
    products = tuple(
        CanonicalProduct(**json.loads(line))
        for line in paths["catalog_path"].read_text(encoding="utf-8").splitlines()
    )
    upstream = json.loads(paths["eligible_set_path"].read_text(encoding="utf-8"))
    if (
        not isinstance(upstream, dict)
        or upstream.get("schema_version") != "1"
        or upstream.get("set_kind") != "image_and_metadata_eligible_products"
        or not isinstance(upstream.get("canonical_ids"), list)
    ):
        raise ValueError("upstream eligible set is malformed")
    upstream_ids = upstream["canonical_ids"]
    if not all(isinstance(value, str) for value in upstream_ids):
        raise ValueError("upstream eligible IDs must be strings")

    result = apply_retrieval_admission(
        products=products,
        upstream_eligible_ids=upstream_ids,
        excluded_product_groups=policy.excluded_product_groups,
    )
    admitted = {
        "schema_version": "1",
        "set_kind": "retrieval_admitted_products",
        "policy_id": policy.config_id,
        "policy_checksum": policy.content_checksum,
        "upstream_set_checksum": result.upstream_set_checksum,
        "canonical_ids": list(result.admitted_ids),
    }
    exclusions = {
        "schema_version": "1",
        "policy_id": policy.config_id,
        "policy_checksum": policy.content_checksum,
        "exclusions": [dict(item) for item in result.exclusions],
    }
    admitted_content = json.dumps(admitted, ensure_ascii=False, indent=2) + "\n"
    exclusions_content = json.dumps(exclusions, ensure_ascii=False, indent=2) + "\n"
    manifest = {
        "schema_version": "1",
        "artifact_kind": "retrieval_admission_manifest",
        "policy_id": policy.config_id,
        "policy_checksum": policy.content_checksum,
        "counts": {
            "upstream_eligible_products": len(upstream_ids),
            "retrieval_admitted_products": len(result.admitted_ids),
            "policy_exclusions": len(result.exclusions),
        },
        "artifacts": {
            "retrieval-product-set.json": _checksum(admitted_content),
            "retrieval-exclusions.json": _checksum(exclusions_content),
        },
    }
    manifest_content = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("retrieval-product-set.json", admitted_content),
        ("retrieval-exclusions.json", exclusions_content),
        ("retrieval-admission-manifest.json", manifest_content),
    ):
        _atomic_write(output_dir / name, content)
    print(json.dumps(manifest["counts"], sort_keys=True))
    return 0


def _checksum(content: str) -> str:
    return f"sha256:{hashlib.sha256(content.encode('utf-8')).hexdigest()}"


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(_main())
