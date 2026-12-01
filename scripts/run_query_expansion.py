"""Run frozen, bounded expansion studies and preserve raw evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from styleos.configuration import load_frozen_config
from styleos.query_expansion import (
    messages_for,
    parse_expansion,
    retrieval_text,
)
from styleos.query_parsing import checkpoint_is_complete, checkpoint_path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(value):
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    )


def load(path):
    cfg = load_frozen_config(path)
    p = cfg.payload
    expected_count = {
        "qwen35-query-expansion-r6": 20,
        "qwen35-query-expansion-r7": 14,
        "qwen35-query-expansion-r8": 14,
    }.get(cfg.config_id)
    if expected_count is None or cfg.state != "frozen":
        raise ValueError("expected frozen r6, r7 or r8 config")
    checkpoint = (
        (
            "Qwen/Qwen3.5-4B",
            "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        )
        if cfg.config_id == "qwen35-query-expansion-r8"
        else (
            "Qwen/Qwen3.5-2B",
            "15852e8c16360a2fea060d615a32b45270f8a8fc",
        )
    )
    if (p["model_id"], p["model_revision"]) != checkpoint:
        raise ValueError("unapproved checkpoint")
    if cfg.config_id == "qwen35-query-expansion-r8":
        if p.get("minimum_available_memory_gib") != 13:
            raise ValueError("r8 requires the conservative memory gate")
        baseline = load(ROOT / "configs/evaluation/qwen35-query-expansion-r6.json")
        for key in ("system_prompt", "examples"):
            if p[key] != baseline.payload[key]:
                raise ValueError("r8 must preserve the r6 prompt and examples")
        if p["queries"] != baseline.payload["queries"][:14]:
            raise ValueError("r8 must preserve the fourteen development queries")
    if (
        p["device"],
        p["dtype"],
        p["local_files_only"],
        p["do_sample"],
        p["thinking"],
    ) != ("mps", "bfloat16", True, False, False):
        raise ValueError("runtime contract differs")
    if p["max_new_tokens"] != 128 or p["maximum_run_seconds"] != 540:
        raise ValueError("runtime budget differs")
    ids = [q["query_id"] for q in p["queries"]]
    if len(ids) != expected_count or len(set(ids)) != expected_count:
        raise ValueError("unexpected query count or duplicate IDs")
    if {e["query"] for e in p["examples"]} & {q["text"] for q in p["queries"]}:
        raise ValueError("demonstration overlaps evaluated queries")
    return cfg


def execute(cfg, fake):
    p = cfg.payload
    mode = "fake" if fake else "official"
    output = ROOT / p["output_dir"] / mode
    if (output / "results.json").exists():
        raise ValueError("results already exist; refusing to overwrite evidence")
    started = time.monotonic()
    state = {
        "mode": mode,
        "status": "starting",
        "model_loaded": False,
        "config_checksum": cfg.content_checksum,
        "completed": 0,
        "total": len(p["queries"]),
    }
    write_json(output / "progress.json", state)
    rows = []
    try:
        runtime = {"python": platform.python_version(), "model_loaded": False}
        if not fake:
            if p.get("minimum_available_memory_gib"):
                from styleos.query_expansion import require_memory_headroom

                runtime["available_memory_gib_before_load"] = require_memory_headroom(
                    p["minimum_available_memory_gib"]
                )
            import torch
            import transformers

            if (
                not checkpoint_is_complete(cfg, ROOT)
                or not torch.backends.mps.is_available()
            ):
                raise RuntimeError("complete local checkpoint and MPS required")
            snapshot = checkpoint_path(cfg, ROOT)
            processor = transformers.AutoProcessor.from_pretrained(
                snapshot, local_files_only=True
            )
            model = (
                transformers.AutoModelForMultimodalLM.from_pretrained(
                    snapshot, local_files_only=True, dtype=torch.bfloat16
                )
                .to("mps")
                .eval()
            )
            state["model_loaded"] = True
            runtime.update(
                {
                    "model_loaded": True,
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "model_id": p["model_id"],
                    "model_revision": p["model_revision"],
                }
            )
        load_seconds = time.monotonic() - started
        state["status"] = "running"
        write_json(output / "progress.json", state)
        for q in p["queries"]:
            tick = time.monotonic()
            raw = '{"brief":"Synthetic output for plumbing verification."}'
            tokens = None
            if not fake:
                messages = messages_for(q["text"], p["system_prompt"], p["examples"])
                rendered = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                encoded = processor(text=[rendered], return_tensors="pt").to("mps")
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded, do_sample=False, max_new_tokens=128
                    )
                completion = generated[:, encoded.input_ids.shape[1] :]
                tokens = int(completion.shape[1])
                raw = processor.batch_decode(completion, skip_special_tokens=True)[0]
            row = {
                **q,
                "raw_output": raw,
                "elapsed_seconds": time.monotonic() - tick,
                "generated_tokens": tokens,
                "validation_error": None,
            }
            try:
                parsed = parse_expansion(raw)
                row.update(
                    {
                        "brief": parsed.brief,
                        "retrieval_text": retrieval_text(q["text"], parsed),
                    }
                )
            except ValueError as error:
                row.update(
                    {
                        "brief": None,
                        "retrieval_text": q["text"],
                        "validation_error": str(error),
                    }
                )
            rows.append(row)
            if not fake:
                runtime["mps_driver_peak_sampled_bytes"] = max(
                    runtime.get("mps_driver_peak_sampled_bytes", 0),
                    torch.mps.driver_allocated_memory(),
                )
            write_json(
                output / "partial.json",
                {"config_checksum": cfg.content_checksum, "rows": rows},
            )
            state.update(
                {"completed": len(rows), "elapsed_seconds": time.monotonic() - started}
            )
            write_json(output / "progress.json", state)
            print(
                json.dumps(
                    {
                        "completed": len(rows),
                        "query_id": q["query_id"],
                        "valid": row["validation_error"] is None,
                    }
                ),
                flush=True,
            )
        result = {
            "mode": mode,
            "status": "complete",
            "config_id": cfg.config_id,
            "config_checksum": cfg.content_checksum,
            "runtime": runtime,
            "load_seconds": load_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "rows": rows,
            "valid_count": sum(r["validation_error"] is None for r in rows),
        }
        result["checksum"] = digest(result)
        write_json(output / "results.json", result)
        state.update({"status": "complete", "valid_count": result["valid_count"]})
        write_json(output / "progress.json", state)
        print(
            json.dumps(
                {
                    "status": "complete",
                    "results": str(output / "results.json"),
                    "seconds": result["elapsed_seconds"],
                }
            ),
            flush=True,
        )
    except Exception as error:
        state.update({"status": "failed", "error": str(error)})
        write_json(output / "progress.json", state)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preflight", "fake", "official", "worker"])
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/evaluation/qwen35-query-expansion-r6.json",
    )
    args = parser.parse_args()
    cfg = load(args.config)
    if args.mode == "preflight":
        ready = checkpoint_is_complete(cfg, ROOT)
        print(
            json.dumps(
                {
                    "ready": ready,
                    "model_loaded": False,
                    "queries": len(cfg.payload["queries"]),
                    "config_checksum": cfg.content_checksum,
                }
            )
        )
        return 0 if ready else 2
    if args.mode == "official":
        child = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "worker",
                "--config",
                str(args.config.resolve()),
            ],
            start_new_session=True,
        )
        try:
            return child.wait(timeout=cfg.payload["maximum_run_seconds"])
        except subprocess.TimeoutExpired:
            progress = ROOT / cfg.payload["output_dir"] / "official/progress.json"
            state = json.loads(progress.read_text()) if progress.exists() else {}
            state.update({"status": "timeout", "reason": "540-second budget exceeded"})
            write_json(progress, state)
            return 3
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
    execute(cfg, fake=args.mode == "fake")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
