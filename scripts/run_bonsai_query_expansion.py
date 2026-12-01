"""Bounded Bonsai 2 expansion experiment via the pinned local Prism llama-server."""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_query_expansion import digest, write_json

from styleos.bonsai_expansion import (
    artifact_paths,
    completion_text,
    load_bonsai_config,
    server_command,
    strip_empty_thinking_wrapper,
    verify_artifacts,
)
from styleos.query_expansion import (
    messages_for,
    parse_expansion,
    require_memory_headroom,
    retrieval_text,
)


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.bind(("127.0.0.1", 0))
        return int(connection.getsockname()[1])


def request_json(url: str, payload: dict[str, object] | None, timeout: float) -> dict:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise TypeError("local server returned non-object JSON")
    return value


def wait_for_server(
    process: subprocess.Popen, base_url: str, maximum_seconds: float, alias: str
) -> None:
    deadline = time.monotonic() + maximum_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"local server exited during startup: {process.returncode}"
            )
        try:
            health = request_json(base_url + "/health", None, 2)
            models = request_json(base_url + "/v1/models", None, 2)
            ids = [
                item.get("id")
                for item in models.get("data", [])
                if isinstance(item, dict)
            ]
            if health.get("status") == "ok" and alias in ids:
                return
        except (OSError, TypeError, ValueError, urllib.error.HTTPError):
            pass
        time.sleep(0.5)
    raise TimeoutError("local server startup exceeded the configured limit")


def execute(config, mode: str) -> None:
    payload = config.payload
    output = ROOT / str(payload["output_dir"]) / mode
    if (output / "results.json").exists():
        raise ValueError("results already exist; refusing to overwrite evidence")
    rows = list(payload["queries"])[:1] if mode == "smoke" else list(payload["queries"])
    started = time.monotonic()
    progress = {
        "mode": mode,
        "status": "starting",
        "model_loaded": False,
        "config_checksum": config.content_checksum,
        "completed": 0,
        "total": len(rows),
    }
    write_json(output / "progress.json", progress)
    server: subprocess.Popen | None = None
    log = None
    results = []
    try:
        runtime: dict[str, object] = {
            "python": platform.python_version(),
            "model_loaded": False,
        }
        if mode != "fake":
            artifacts = verify_artifacts(config, ROOT)
            if not artifacts["ready"]:
                raise RuntimeError(
                    str(artifacts.get("reason", "local artifacts incomplete"))
                )
            runtime["available_memory_gib_before_load"] = require_memory_headroom(
                float(payload["minimum_available_memory_gib"])
            )
            paths = artifact_paths(config, ROOT)
            port = free_loopback_port()
            base_url = f"http://127.0.0.1:{port}"
            output.mkdir(parents=True, exist_ok=True)
            log = (output / "server.log").open("w", encoding="utf-8")
            server_env = os.environ.copy()
            binary_dir = str(paths["binary"].parent)
            for library_path in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
                existing = server_env.get(library_path)
                server_env[library_path] = (
                    binary_dir if not existing else f"{binary_dir}:{existing}"
                )
            server = subprocess.Popen(
                server_command(
                    paths["binary"],
                    paths["model"],
                    port,
                    int(payload["context_tokens"]),
                    int(payload["seed"]),
                    config.config_id,
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=server_env,
            )
            progress["status"] = "loading_model"
            write_json(output / "progress.json", progress)
            wait_for_server(
                server,
                base_url,
                float(payload["maximum_start_seconds"]),
                config.config_id,
            )
            progress["model_loaded"] = True
            runtime.update(
                {
                    "model_loaded": True,
                    "model_id": payload["model_id"],
                    "model_revision": payload["model_revision"],
                    "model_sha256": artifacts["model_sha256"],
                    "server_release": payload["server_release"],
                    "server_binary_sha256": artifacts["server_binary_sha256"],
                    "setup_config_checksum": json.loads(
                        artifact_paths(config, ROOT)["manifest"].read_text(encoding="utf-8")
                    )["config_checksum"],
                    "backend": "Prism llama.cpp Metal, localhost",
                }
            )
        load_seconds = time.monotonic() - started
        progress["status"] = "running"
        write_json(output / "progress.json", progress)
        for query in rows:
            tick = time.monotonic()
            raw = '{"brief":"Synthetic output for plumbing verification."}'
            tokens = None
            if mode != "fake":
                response = request_json(
                    base_url + "/v1/chat/completions",
                    {
                        "model": config.config_id,
                        "messages": messages_for(
                            query["text"], payload["system_prompt"], payload["examples"]
                        ),
                        "temperature": 0,
                        "seed": payload["seed"],
                        "max_tokens": payload["max_new_tokens"],
                        "stream": False,
                    },
                    float(payload["maximum_query_seconds"]),
                )
                raw, tokens = completion_text(response)
            row = {
                **query,
                "raw_output": raw,
                "transport_normalized_output": strip_empty_thinking_wrapper(raw),
                "elapsed_seconds": time.monotonic() - tick,
                "generated_tokens": tokens,
                "validation_error": None,
            }
            try:
                expansion = parse_expansion(
                    row["transport_normalized_output"],
                    max_words=int(payload.get("max_brief_words", 45)),
                )
                row.update(
                    {
                        "brief": expansion.brief,
                        "retrieval_text": retrieval_text(query["text"], expansion),
                    }
                )
            except ValueError as error:
                row.update(
                    {
                        "brief": None,
                        "retrieval_text": query["text"],
                        "validation_error": str(error),
                    }
                )
            results.append(row)
            write_json(
                output / "partial.json",
                {"config_checksum": config.content_checksum, "rows": results},
            )
            progress.update(
                {
                    "completed": len(results),
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
            write_json(output / "progress.json", progress)
            print(
                json.dumps(
                    {
                        "completed": len(results),
                        "query_id": query["query_id"],
                        "valid": row["validation_error"] is None,
                    }
                ),
                flush=True,
            )
        report = {
            "mode": mode,
            "status": "complete",
            "config_id": config.config_id,
            "config_checksum": config.content_checksum,
            "runtime": runtime,
            "load_seconds": load_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "rows": results,
            "valid_count": sum(row["validation_error"] is None for row in results),
        }
        report["checksum"] = digest(report)
        write_json(output / "results.json", report)
        progress.update({"status": "complete", "valid_count": report["valid_count"]})
        write_json(output / "progress.json", progress)
        print(
            json.dumps({"status": "complete", "results": str(output / "results.json")}),
            flush=True,
        )
    except Exception as error:
        progress.update({"status": "failed", "error": str(error)})
        write_json(output / "progress.json", progress)
        raise
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if log is not None:
            log.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["preflight", "fake", "smoke", "official", "worker"]
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/evaluation/bonsai2-query-expansion-r9.json",
    )
    parser.add_argument("--worker-mode", choices=["smoke", "official"])
    args = parser.parse_args()
    config = load_bonsai_config(args.config, ROOT)
    if args.mode == "preflight":
        report = verify_artifacts(config, ROOT)
        report["config_checksum"] = config.content_checksum
        print(json.dumps(report, sort_keys=True))
        return 0 if report["ready"] else 2
    if args.mode == "fake":
        execute(config, "fake")
        return 0
    if args.mode == "worker":
        if args.worker_mode is None:
            raise ValueError("worker mode is required")
        execute(config, args.worker_mode)
        return 0
    child = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "worker",
            "--worker-mode",
            args.mode,
            "--config",
            str(args.config.resolve()),
        ],
        start_new_session=True,
    )
    try:
        return child.wait(timeout=float(config.payload["maximum_run_seconds"]))
    except subprocess.TimeoutExpired:
        output = ROOT / str(config.payload["output_dir"]) / args.mode
        progress_path = output / "progress.json"
        state = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        state.update(
            {"status": "timeout", "reason": "configured run deadline exceeded"}
        )
        write_json(progress_path, state)
        return 3
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
