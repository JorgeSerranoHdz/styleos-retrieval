"""Capture preregistered public source candidates without garment keyword windows."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from run_query_expansion import write_json

from styleos.retrieval.source_context import readable_document


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--limit", type=int, default=2, choices=(1, 2, 3, 4))
    cli.add_argument("--case")
    cli.add_argument("--fake", action="store_true")
    args = cli.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    inputs = {"manifest_sha256": signature, "fake": args.fake}
    path = args.output / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != inputs:
        raise ValueError("different acquisition inputs already saved")
    write_json(path, inputs)
    for case, candidates in manifest.items():
        if args.case and args.case != case:
            continue
        if len(candidates) > 4:
            raise ValueError("more than four candidates")
        for index, url in enumerate(candidates[: args.limit]):
            key = hashlib.sha256(url.encode()).hexdigest()[:16]
            record = args.output / (key + ".json")
            if record.exists():
                continue
            result = {"url": url, "fake": args.fake, "case": case, "candidate": index}
            start = time.monotonic()
            try:
                if args.fake:
                    result.update(method="fake", published=None)
                else:
                    context, raw = readable_document(url)
                    result.update(context)
                    write_json(args.output / (key + "-raw.json"), raw)
            except (ValueError, OSError, TimeoutError) as exc:
                result["error"] = str(exc)
            result["seconds"] = time.monotonic() - start
            write_json(record, result)
            print(case, index, result.get("error", "captured"), flush=True)


if __name__ == "__main__":
    main()
