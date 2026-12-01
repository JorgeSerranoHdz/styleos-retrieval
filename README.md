# StyleOS

StyleOS retrieves menswear from a catalogue of 12,109 H&M article/colorways.
A single search box handles requests such as “show me grey sweatshirts” and
“clothes for a summer evening date by the sea”. Each result is a catalogue
product with its photograph, name and colour.

## How search works

Direct garment searches encode the request locally with Qwen3-VL-Embedding-2B.
The ranker compares the query with two 2,048-dimensional vectors per product,
one for its image and one for its catalogue description. Recognized garment
types and colours restrict which products can appear.

For a style or occasion, a hosted planner translates the request into garment
descriptions or asks for clarification. Each description goes through local
retrieval. The demo interleaves the lists, removes duplicate article IDs and
returns up to ten products. A separate research pipeline studies taste profiles
built from liked and disliked items.

## Install and test

Use Python 3.12 and uv. Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python scripts/run_quality_checks.py
```

The test suite uses synthetic inputs and runs without the H&M dataset, model
weights or API credentials.

## Run the demo

Both the live demo and the simulated preview need the prepared catalogue,
product images and matching embedding matrices. Obtain the source dataset
under its terms, then use the catalogue preparation and embedding scripts with
the frozen configuration. See the [data layout](data/README.md),
[preparation stages](scripts/README.md) and [configurations](configs/README.md).

With those assets in place, start a preview with simulated plans and query vectors.

```sh
.venv/bin/python scripts/serve_styleos.py --fake --port 8781
```

Open [the local preview](http://127.0.0.1:8781/). For live search, the tested
setup uses Apple Silicon, the pinned Qwen checkpoint and Metal. Style requests
also need an OpenAI API key with access to the configured planner. The macOS
launcher reads the key from Keychain and passes it to the server process.

```sh
uv sync --locked --extra local-model
sh scripts/with_openai_key.sh save
sh scripts/with_openai_key.sh run .venv/bin/python scripts/serve_styleos.py
```

Open [the live demo](http://127.0.0.1:8780/). Direct searches stay on the Mac.
For style searches, the server sends the request and product-type vocabulary
to the planner. Photos, product vectors and the response ledger stay local.
The alternative local-planner experiment runs via `scripts/serve_retrieval.py`
with its separate Bonsai checkpoint.

## Evaluation

On eight frozen direct-search requests, all 71 returned products met the
catalogue type, colour and description criteria. Mean Recall@10 was 57.45%,
the highest possible average for those requests with a ten-item cap. For
example, the catalogue contained 196 matching white shirts, while the result
list could show ten. These figures measure metadata agreement. Cultural
relevance and visual quality require separate judgments.

The portfolio evaluation uses the same search and cache as the demo. This
command exercises its eleven cases with simulated inference and writes a new
report. Live style-plan replay also requires the corresponding saved ledger.
See the [frozen cases](configs/evaluation/studies/portfolio-eval-cases.json).

```sh
.venv/bin/python scripts/evaluate_portfolio_demo.py --fake --output data/derived/evaluation/portfolio-preview.json
```

StyleOS is an independent research project. The H&M name and wordmark identify
the source catalogue. The wordmark vector is credited to Afrank99 on
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:H%26M-Logo.svg).
