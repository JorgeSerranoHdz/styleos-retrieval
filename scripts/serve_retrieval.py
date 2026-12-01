"""Local interactive StyleOS demo. A search loads at most one model at a time."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice, zip_longest
from pathlib import Path

import numpy as np
from run_transfer_comparison import (
    CATALOG,
    ENCODER,
    JOB,
    PROMPT,
    ROOT,
    STAGE_SECONDS,
    DeterministicFakeEncoder,
    explicit_color_groups,
    load_embedding_job_config,
    load_encoder_config,
    official_products,
    planner,
    protocol,
    require_memory_headroom,
    resolve_product_types,
    search_product_types,
    validate_embedding_batch,
    validate_plan,
)

PAGE = ROOT / "scripts/templates/retrieval-demo.html"
MODES = ("ideas", "item")
STOPPING = threading.Event()
LIMIT = 10


def catalog():
    with CATALOG.open() as source:
        return {p["canonical_id"]: p for p in map(json.loads, source)}


def validate_request(data):
    if not isinstance(data, dict) or data.get("mode") not in MODES:
        raise ValueError("Selecciona un modo de búsqueda.")
    query = data.get("query")
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 500:
        raise ValueError("Escribe una consulta de entre 1 y 500 caracteres.")
    return data["mode"], query.strip()


def rank_direct(matrices, vector):
    # Same global standardization, 100+100 pool and ID tie-break as the frozen top five.
    ids = np.asarray(matrices.canonical_ids)
    text, image = matrices.text @ vector, matrices.image @ vector
    pool = np.union1d(np.lexsort((ids, -text))[:100], np.lexsort((ids, -image))[:100])
    standardized = [(s - s.mean()) / max(float(s.std()), 1e-6) for s in (text, image)]
    scores = 0.5 * (standardized[0] + standardized[1])
    return ids[pool[np.lexsort((ids[pool], -scores[pool]))[:LIMIT]]].tolist()


def rank_branches(matrices, products, searches, vectors):
    ids = matrices.canonical_ids
    types = [products[i]["product_type_name"] for i in ids]
    colors = np.asarray([products[i]["colour_group_name"] for i in ids])
    branches = []
    for search, vector in zip(searches, vectors, strict=True):
        description = search["description"]
        palette = explicit_color_groups(description)
        hits = search_product_types(
            identifiers=ids,
            product_types=types,
            allowed_types=resolve_product_types(description, search["types"]),
            eligibility=np.isin(colors, palette) if palette else None,
            query=vector,
            text=matrices.text,
            image=matrices.image,
        )
        branches.append([hit.canonical_id for hit in hits])
    by_depth = (
        item for level in zip_longest(*branches) for item in level if item is not None
    )
    return list(islice(dict.fromkeys(by_depth), LIMIT))


def run_stage(stage, directory, fake):
    request = json.loads((directory / "request.json").read_text())
    mode, query = validate_request(request)
    products = catalog()
    if stage == "plan":
        with planner(directory, fake, {}) as generate:
            raw = generate(query)
        try:
            return validate_plan(
                raw, {p["product_type_name"] for p in products.values()}
            )
        except ValueError as error:
            raise ValueError(
                "El planificador no pudo generar búsquedas válidas para esta petición. "
                "Prueba a describir la ocasión con otras palabras."
            ) from error

    job = load_embedding_job_config(JOB)
    matrices = official_products(job)
    searches = (
        json.loads((directory / "plan.json").read_text())["searches"]
        if mode == "ideas"
        else []
    )
    texts = [s["description"] for s in searches] if mode == "ideas" else [query]
    if fake:
        adapter = DeterministicFakeEncoder()
    else:
        from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

        require_memory_headroom(8)
        adapter = Qwen3VLEmbeddingAdapter(
            load_encoder_config(ENCODER),
            batch_size=1,
            project_root=ROOT,
            visual_token_budget=256,
        )
    vectors = np.asarray(
        validate_embedding_batch(adapter.encode_queries(texts), len(texts)),
        dtype=np.float32,
    )
    ranked = (
        rank_direct(matrices, vectors[0])
        if mode == "item"
        else rank_branches(matrices, products, searches, vectors)
    )
    image_dir = job.resolve_paths(ROOT)["image_dir"]
    output = []
    for item in ranked:
        p = products[item]
        article = p["article_id"]
        if not (image_dir / (article + ".jpg")).is_file():
            raise ValueError(f"Falta la imagen de {article}.")
        output.append(
            {
                "id": article,
                "name": p["product_name"],
                "type": p["product_type_name"],
                "color": p["colour_group_name"],
                "description": p.get("detail_description") or "",
                "image": f"/images/{article}.jpg",
            }
        )
    return {
        "mode": mode,
        "query": query,
        "products": output,
        "fake": fake,
        "catalogue_size": len(matrices.canonical_ids),
        "revision": matrices.generation_signature,
    }


def isolated(stage, directory, fake):
    args = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--directory",
        str(directory),
    ]
    if fake:
        args.append("--fake")
    proc = subprocess.Popen(args, start_new_session=True)
    try:
        deadline = time.monotonic() + STAGE_SECONDS
        while proc.poll() is None:
            if STOPPING.wait(0.25):
                raise RuntimeError("La demo se ha cerrado.")
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(args, STAGE_SECONDS)
        if proc.returncode:
            error = directory / "error.json"
            raise RuntimeError(
                json.loads(error.read_text())
                if error.exists()
                else "Falló el proceso de búsqueda."
            )
    finally:
        # The planner can own a child Metal server; terminate the entire group.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


@contextmanager
def model_lock():
    """Serialize local model work across CLI workers and both demo servers."""
    root = ROOT / "data/derived/evaluation/local-retrieval-demo"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "models.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BlockingIOError(
                "Hay otra búsqueda en curso. Inténtalo cuando termine."
            ) from error
        yield root


def search_request(mode, query, fake):
    with model_lock() as root, tempfile.TemporaryDirectory(dir=root) as tmp:
        directory = Path(tmp)
        (directory / "request.json").write_text(
            json.dumps({"mode": mode, "query": query})
        )
        if mode == "ideas":
            isolated("plan", directory, fake)
        isolated("rank", directory, fake)
        return json.loads((directory / "rank.json").read_text())


def serve(port, fake):
    protocol()
    job = load_embedding_job_config(JOB)
    matrices = official_products(job)
    articles = {i.removeprefix("hm:") for i in matrices.canonical_ids}
    image_dir = job.resolve_paths(ROOT)["image_dir"]
    del matrices

    # Entries live only for this server, which pins the planner, encoder and job at startup.
    # Publishing a new matrix manifest or planning prompt also starts a new cache key.
    manifest = job.resolve_paths(ROOT)["output_dir"] / "embedding-manifest.json"

    @lru_cache(maxsize=32)
    def cached_search(mode, query, revision):
        return search_request(mode, query, fake)

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, body, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Cache-Control",
                "private, max-age=86400" if kind == "image/jpeg" else "no-store",
            )
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, data):
            self.send_bytes(
                status, json.dumps(data).encode(), "application/json; charset=utf-8"
            )

        def do_GET(self):
            if self.path == "/":
                self.send_bytes(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self.send_json(200, {"fake": fake, "products": len(articles)})
            else:
                match = re.fullmatch(r"/images/([0-9]{10})\.jpg", self.path)
                if match and match[1] in articles:
                    image = image_dir / (match[1] + ".jpg")
                    if image.is_file():
                        self.send_bytes(200, image.read_bytes(), "image/jpeg")
                        return
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/search":
                self.send_error(404)
                return
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != host or self.headers.get("Origin") not in (
                None,
                f"http://{host}",
            ):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    self.headers.get_content_type() != "application/json"
                    or not 0 < size <= 8192
                ):
                    raise ValueError("Formato de consulta no válido.")
                mode, query = validate_request(json.loads(self.rfile.read(size)))
            except (ValueError, TypeError) as error:
                self.send_json(400, {"error": str(error)})
                return
            try:
                revision = (manifest.stat().st_mtime_ns, PROMPT.stat().st_mtime_ns)
                result = cached_search(mode, query, revision)
            except BlockingIOError as error:
                self.send_json(409, {"error": str(error)})
            except subprocess.TimeoutExpired:
                self.send_json(
                    503, {"error": "La búsqueda ha superado su tiempo máximo."}
                )
            except (OSError, RuntimeError) as error:
                self.send_json(503, {"error": str(error)})
            else:
                self.send_json(200, result)

    class LocalServer(ThreadingHTTPServer):
        daemon_threads = False

        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(10)
            return connection, address

    with LocalServer(("127.0.0.1", port), Handler) as server:
        print(
            f"StyleOS {'simulado' if fake else 'local'} http://127.0.0.1:{server.server_port}",
            flush=True,
        )
        try:
            server.serve_forever()
        finally:
            STOPPING.set()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--stage", choices=("plan", "rank"), help=argparse.SUPPRESS)
    cli.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.stage:
        try:
            value = run_stage(args.stage, args.directory, args.fake)
        except Exception as error:
            message = str(error)
            memory = re.match(
                r"memory gate: ([0-9.]+) GiB available; ([0-9.]+) GiB required", message
            )
            if memory:
                message = (
                    f"Hay {memory[1]} GiB disponibles y esta etapa necesita {memory[2]} GiB. "
                    "Cierra aplicaciones que no uses y vuelve a buscar."
                )
            (args.directory / "error.json").write_text(json.dumps(message))
            raise
        (args.directory / (args.stage + ".json")).write_text(json.dumps(value))
    else:

        def stop(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        try:
            serve(args.port, args.fake)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
