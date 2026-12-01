"""Run the bounded local Qwen query-parser benchmark without catalogue access."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
from collections.abc import Mapping
from pathlib import Path


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _paths(config: Mapping[str, object], root: Path) -> tuple[Path, Path]:
    output = root / _required_string(config, "output_dir")
    return output, output / "parses.json"


def _queries(config: Mapping[str, object]) -> list[Mapping[str, object]]:
    from styleos.query_parsing import QueryParserBenchmarkError

    raw_queries = config.get("queries")
    if not isinstance(raw_queries, list):
        raise QueryParserBenchmarkError("queries must be a list")
    queries: list[Mapping[str, object]] = []
    for query in raw_queries:
        if not isinstance(query, Mapping):
            raise QueryParserBenchmarkError("query entry must be an object")
        queries.append(query)
    return queries


def _preflight(config_path: Path, root: Path) -> dict[str, object]:
    from styleos.query_parsing import (
        checkpoint_is_complete,
        checkpoint_path,
        load_benchmark_config,
    )

    config = load_benchmark_config(config_path)
    payload = config.payload
    snapshot = checkpoint_path(config, root)
    checkpoint_present = checkpoint_is_complete(config, root)
    return {
        "status": "ready" if checkpoint_present else "checkpoint_setup_required",
        "qwen_loaded": False,
        "config_id": config.config_id,
        "config_checksum": config.content_checksum,
        "query_count": len(_queries(payload)),
        "checkpoint_path": str(snapshot),
        "checkpoint_present": checkpoint_present,
        "network_download_permitted": False,
        "next_action": "run fake or download the pinned checkpoint through the separate approved setup command",
    }


def _run(config_path: Path, root: Path, *, mode: str) -> dict[str, object]:
    from styleos.query_parsing import (
        deterministic_fake_parse,
        load_benchmark_config,
        validate_parse,
    )

    config = load_benchmark_config(config_path)
    payload = config.payload
    output, destination = _paths(payload, root)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    runtime: dict[str, object] = {
        "adapter": "deterministic_fake_query_parser",
        "model_loaded": False,
    }
    if mode == "official":
        parser = _official_parser(config, root)
        runtime = parser["runtime"]
    else:
        parser = None
    for query in _queries(payload):
        query_id = _required_string(query, "query_id")
        query_text = _required_string(query, "text")
        parsed = (
            deterministic_fake_parse(query_text)
            if parser is None
            else parser["parse"](query_text)
        )
        rows.append(
            {
                "query_id": query_id,
                "query_text": query_text,
                "parse": validate_parse(parsed),
            }
        )
    artifact = {
        "artifact_kind": "qwen_query_parser_benchmark_parses",
        "artifact_mode": mode,
        "config_checksum": config.content_checksum,
        "parse_count": len(rows),
        "rows": rows,
        "runtime": runtime,
    }
    if mode == "official":
        artifact["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    artifact["artifact_checksum"] = _checksum(artifact)
    destination.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "artifact_kind": "qwen_query_parser_benchmark_manifest",
        "status": "complete",
        "artifact_mode": mode,
        "config_checksum": config.content_checksum,
        "parses_checksum": _file_checksum(destination),
        "parse_count": len(rows),
        "qwen_loaded": mode == "official",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "status": "complete",
        "qwen_loaded": mode == "official",
        "parse_count": len(rows),
        "parse_path": str(destination),
    }


def _prepare_annotation(config_path: Path, root: Path) -> dict[str, object]:
    from styleos.query_parsing import (
        QueryParserBenchmarkError,
        load_benchmark_config,
        validate_parse,
    )

    config = load_benchmark_config(config_path)
    output, source = _paths(config.payload, root)
    try:
        artifact = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise QueryParserBenchmarkError(
            "official parser artifact is required before annotation"
        ) from error
    rows = artifact.get("rows") if isinstance(artifact, Mapping) else None
    if (
        not isinstance(artifact, Mapping)
        or artifact.get("artifact_mode") != "official"
        or artifact.get("config_checksum") != config.content_checksum
        or not isinstance(rows, list)
        or len(rows) != len(_queries(config.payload))
    ):
        raise QueryParserBenchmarkError(
            "only complete official parser output may enter human annotation"
        )
    visible: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise QueryParserBenchmarkError("parser output row is malformed")
        query_id = _required_string(row, "query_id")
        query_text = _required_string(row, "query_text")
        visible.append(
            {
                "query_id": query_id,
                "query_text": query_text,
                "parse": validate_parse(row.get("parse")),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    pool = {"rows": visible, "config_checksum": config.content_checksum}
    pool_checksum = _checksum(pool)
    (output / "audit-pool.json").write_text(
        json.dumps(
            {**pool, "pool_checksum": pool_checksum},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    annotation = output / "annotation.html"
    _write_annotation_html(annotation, visible, pool_checksum)
    return {
        "status": "awaiting_human_audit",
        "qwen_loaded": False,
        "query_count": len(visible),
        "annotation": str(annotation),
    }


def _write_annotation_html(
    path: Path, rows: list[dict[str, object]], pool_checksum: str
) -> None:
    encoded_rows = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    storage_key = f"styleos-query-parser-r3:{pool_checksum}"
    page = f"""<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>StyleOS · query parser audit</title><style>:root{{font-family:ui-sans-serif,system-ui,sans-serif;color:#181815;background:#f6f6f3}}body{{margin:0}}main{{max-width:900px;margin:auto;padding:28px 20px 60px}}h1{{margin:0 0 7px}}.muted{{color:#65655f;line-height:1.45}}.card{{margin-top:20px;background:#fff;border-radius:18px;padding:20px;box-shadow:0 5px 24px #00000012}}.query{{font-size:21px;line-height:1.35;margin:0 0 18px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f2;padding:15px;border-radius:10px;line-height:1.45}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}label{{font-weight:650;display:grid;gap:7px}}select,input,textarea,button{{font:inherit;border:1px solid #c9c9bf;border-radius:9px;padding:9px 11px;background:#fff}}textarea{{min-height:74px;resize:vertical}}.toolbar{{display:flex;gap:10px;align-items:center;margin-top:16px}}#save{{background:#181815;color:#fff}}#export{{margin-left:auto;background:#181815;color:#fff}}@media(max-width:620px){{.grid{{grid-template-columns:1fr}}.toolbar{{flex-wrap:wrap}}#export{{margin-left:0}}}}</style></head><body><main><header><h1>Query-parser audit</h1><div class=\"muted\">Judge whether the structured interpretation stays faithful to the raw English request. Do not judge retrieval quality; no catalogue is involved.</div><strong id=\"progress\"></strong></header><section class=\"card\"><p class=\"query\" id=\"query\"></p><pre id=\"parse\"></pre><div class=\"grid\"><label>Fidelity<select id=\"fidelity\"><option value=\"\">Choose…</option><option value=\"0\">0 · contradicts / unusable</option><option value=\"1\">1 · weak</option><option value=\"2\">2 · mostly faithful</option><option value=\"3\">3 · clearly faithful</option></select></label><label>Unsupported detail<select id=\"over\"><option value=\"\">Choose…</option><option value=\"false\">No</option><option value=\"true\">Yes</option></select></label><label>Unsafe stereotype<select id=\"unsafe\"><option value=\"\">Choose…</option><option value=\"false\">No</option><option value=\"true\">Yes</option></select></label></div><label style=\"margin-top:14px\">Optional note<textarea id=\"note\" placeholder=\"What was preserved, invented, or ambiguous?\"></textarea></label></section><div class=\"toolbar\"><label>Reviewer <input id=\"reviewer\" placeholder=\"reviewer ID\"></label><button id=\"previous\">Previous</button><button id=\"save\">Save & next</button><button id=\"export\">Export JSONL</button></div></main><script>const rows={encoded_rows};const storageKey={json.dumps(storage_key)};const saved=JSON.parse(localStorage.getItem(storageKey)||'{{}}');const judgments=saved.judgments||{{}};const history=saved.history||[];let index=Math.min(Number(saved.index??0),rows.length-1);const byId=id=>document.getElementById(id);const reviewer=byId('reviewer');reviewer.value=saved.reviewer||'';function persist(){{localStorage.setItem(storageKey,JSON.stringify({{index,judgments,history,reviewer:reviewer.value}}));}}function render(){{const r=rows[index],j=judgments[r.query_id];byId('query').textContent=r.query_text;byId('parse').textContent=JSON.stringify(r.parse,null,2);byId('fidelity').value=j?.fidelity??'';byId('over').value=j?.over_specifies===undefined?'':String(j.over_specifies);byId('unsafe').value=j?.unsafe_or_stereotyped===undefined?'':String(j.unsafe_or_stereotyped);byId('note').value=j?.note??'';byId('progress').textContent=`${{Object.keys(judgments).length}} / ${{rows.length}}`;}}function save(){{if(!reviewer.value.trim()){{alert('Enter reviewer first.');return false;}}const fidelity=byId('fidelity').value,over=byId('over').value,unsafe=byId('unsafe').value;if(!fidelity||!over||!unsafe){{alert('Complete all three audit fields.');return false;}}const r=rows[index],previous=judgments[r.query_id],timestamp=new Date().toISOString(),suffix=crypto.randomUUID?.()||Math.random().toString(36).slice(2);const judgment={{judgment_id:`${{r.query_id}}|${{timestamp}}|${{suffix}}`,query_id:r.query_id,fidelity:Number(fidelity),over_specifies:over==='true',unsafe_or_stereotyped:unsafe==='true',note:byId('note').value.trim()||null,reviewer_id:reviewer.value.trim(),created_at:timestamp,supersedes:previous?.judgment_id||null}};judgments[r.query_id]=judgment;history.push(judgment);persist();return true;}}byId('save').onclick=()=>{{if(!save())return;const next=rows.findIndex((r,i)=>i>index&&!judgments[r.query_id]);index=next>=0?next:Math.min(index+1,rows.length-1);persist();render();}};byId('previous').onclick=()=>{{index=Math.max(0,index-1);persist();render();}};reviewer.onchange=persist;byId('export').onclick=()=>{{if(Object.keys(judgments).length!==rows.length){{alert('Complete every query before exporting.');return;}}const body=history.map(j=>JSON.stringify(j)).join('\\n')+'\\n';const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([body],{{type:'application/jsonl'}}));link.download='query-parser-r2-audit.jsonl';link.click();URL.revokeObjectURL(link.href);}};render();</script></body></html>"""
    path.write_text(page, encoding="utf-8")


def _official_parser(config, root: Path):  # type: ignore[no-untyped-def]
    from styleos.query_parsing import (
        QueryParserBenchmarkError,
        checkpoint_path,
        extract_json_object,
        schema_instruction,
    )

    snapshot = checkpoint_path(config, root)
    if not snapshot.is_dir():
        raise QueryParserBenchmarkError(
            "pinned parser checkpoint is absent; setup is a separate owner-approved gate"
        )
    try:
        import torch
        import transformers

        AutoProcessor = transformers.AutoProcessor
        AutoModelForMultimodalLM = transformers.AutoModelForMultimodalLM  # type: ignore[reportAttributeAccessIssue]
    except ImportError as error:
        raise QueryParserBenchmarkError(
            "local parser dependencies are not installed"
        ) from error
    if not torch.backends.mps.is_available():
        raise QueryParserBenchmarkError(
            "MPS is unavailable; parser must not fall back to CPU"
        )
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = (
        AutoModelForMultimodalLM.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16
        )
        .to("mps")
        .eval()
    )
    system = _required_string(config.payload, "parser_prompt")
    schema = schema_instruction(config)

    def parse(query_text: str) -> dict[str, object]:
        user = f"Raw user query (English): {query_text}\nRequired JSON schema: {schema}"
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ]
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        encoded = processor(text=[rendered], return_tensors="pt", padding=True).to(
            "mps"
        )
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=int(config.payload["max_new_tokens"]),
            )
        completion = generated[:, encoded.input_ids.shape[1] :]
        return extract_json_object(
            processor.batch_decode(completion, skip_special_tokens=True)[0]
        )

    return {
        "parse": parse,
        "runtime": {
            "adapter": "qwen35_2b_local",
            "model_loaded": True,
            "model_id": config.payload["model_id"],
            "model_revision": config.payload["model_revision"],
            "device": "mps",
            "dtype": "bfloat16",
            "python": platform.python_version(),
        },
    }


def _required_string(value: Mapping[str, object], key: str) -> str:
    from styleos.query_parsing import QueryParserBenchmarkError

    result = value.get(key)
    if not isinstance(result, str) or not result:
        raise QueryParserBenchmarkError(f"{key} is required")
    return result


def _checksum(value: object) -> str:
    rendered = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(rendered).hexdigest()


def _file_checksum(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    root = _root()
    sys.path.insert(0, str(root / "src"))
    from styleos.query_parsing import QueryParserBenchmarkError

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("preflight", "fake", "official", "prepare-annotation")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evaluation/qwen35-query-parser-benchmark-r5.json"),
    )
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            result = _preflight(root / args.config, root)
        elif args.command == "prepare-annotation":
            result = _prepare_annotation(root / args.config, root)
        else:
            result = _run(root / args.config, root, mode=args.command)
    except (OSError, QueryParserBenchmarkError) as error:
        print(
            json.dumps(
                {"status": "blocked", "qwen_loaded": False, "error": str(error)},
                ensure_ascii=False,
            )
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
