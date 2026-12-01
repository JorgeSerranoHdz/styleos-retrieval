"""Download a pinned public GGUF and publish it only after size/hash validation."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fake", action="store_true")
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads(args.config.read_text())
    destination = root / config["model_path"]
    if len(config["revision"]) != 40 or not config["model_sha256"].startswith(
        "sha256:"
    ):
        raise ValueError("pinned revision and checksum required")
    if args.fake:
        print(
            json.dumps(
                {
                    "fake": True,
                    "destination": str(destination),
                    "bytes": config["model_bytes"],
                }
            )
        )
        return
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    state = {"config": config, "status": "downloading", "pid": os.getpid()}
    start = time.monotonic()

    def publish():
        (args.output / "acquisition.json").write_text(json.dumps(state, indent=2))

    publish()
    try:
        if destination.exists():
            downloaded = destination
        else:
            from huggingface_hub import hf_hub_download

            downloaded = Path(
                hf_hub_download(
                    repo_id=config["model_id"],
                    revision=config["revision"],
                    filename=destination.name,
                    token=False,
                    local_dir=destination.parent / (".download-" + destination.stem),
                )
            )
        state["status"] = "verifying"
        publish()
        if downloaded.stat().st_size != config["model_bytes"]:
            raise ValueError("download size differs")
        with downloaded.open("rb") as handle:
            signature = "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
        if signature != config["model_sha256"]:
            raise ValueError("download hash differs")
        if downloaded != destination:
            downloaded.replace(destination)
        state.update(
            status="complete", sha256=signature, seconds=time.monotonic() - start
        )
        publish()
        print(json.dumps(state))
    except BaseException as exc:
        state.update(status="failed", error=str(exc), seconds=time.monotonic() - start)
        publish()
        raise


if __name__ == "__main__":
    main()
