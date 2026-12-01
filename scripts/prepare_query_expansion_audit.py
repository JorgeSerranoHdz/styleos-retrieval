"""Build a source-bound human review of a completed official expansion run."""

from __future__ import annotations

import argparse
import json

from run_query_expansion import ROOT, digest, load

from styleos.bonsai_expansion import load_bonsai_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/evaluation/qwen35-query-expansion-r6.json"
    )
    config_path = ROOT / parser.parse_args().config
    config_id = json.loads(config_path.read_text(encoding="utf-8"))["config_id"]
    cfg = (
        load_bonsai_config(config_path, ROOT)
        if config_id.startswith("bonsai2-query-expansion-r")
        else load(config_path)
    )
    output = ROOT / cfg.payload["output_dir"] / "official"
    result = json.loads((output / "results.json").read_text())
    checksum = result["checksum"]
    if digest({k: v for k, v in result.items() if k != "checksum"}) != checksum:
        raise ValueError("results checksum differs")
    if result["mode"] != "official" or result["status"] != "complete":
        raise ValueError("only completed official evidence can be annotated")
    if result["config_checksum"] != cfg.content_checksum:
        raise ValueError("config differs")
    expected = [(q["query_id"], q["text"], q["split"]) for q in cfg.payload["queries"]]
    actual = [(q["query_id"], q["text"], q["split"]) for q in result["rows"]]
    if expected != actual:
        raise ValueError("query coverage or ordering differs")
    data = {
        "config_id": cfg.config_id,
        "config_checksum": cfg.content_checksum,
        "source_checksum": checksum,
        "rows": result["rows"],
    }
    template = (ROOT / "scripts/templates/query-expansion-audit.html").read_text()
    page = template.replace(
        "__AUDIT_DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    )
    destination = output / "annotation.html"
    destination.write_text(page)
    print(
        json.dumps({"status": "awaiting_human_review", "annotation": str(destination)})
    )


if __name__ == "__main__":
    main()
