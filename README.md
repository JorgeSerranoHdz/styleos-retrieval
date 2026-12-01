# StyleOS

I built StyleOS as a side project to explore a fairly practical question. Can a
search system turn an idea about how someone wants to dress into useful results
from a real clothing catalogue?

The demo searches 12,109 H&M menswear article/colourways. You can ask for a
specific item, such as “show me grey sweatshirts”, or describe a style or occasion,
such as “an everyday look inspired by Steve McQueen”. It returns up to ten
catalogue products, each with its photograph, name and colour.

The project covers data preparation, local multimodal embeddings, query
expansion, retrieval and evaluation.

## Clone and check the project

You need Python 3.12 and uv. From a terminal, run

```sh
git clone https://github.com/JorgeSerranoHdz/styleos-retrieval.git
cd styleos-retrieval
uv sync --locked
uv run --locked python scripts/run_quality_checks.py
```

The quality command runs linting, type checking and the test suite. The 248 tests
use synthetic fixtures and run without the dataset, model weights or API keys.

## Run the demo

The catalogue, product images, model weights and generated embeddings are stored
locally and excluded from Git. A fresh clone is enough to run the tests. Running
the web demo also requires those assets, including in simulated mode.

The preparation pipeline builds a canonical catalogue from the source H&M CSV,
acquires and validates product images, applies the menswear admission policy,
and creates compact metadata documents. The paired embedding job then produces
image and text matrices in the same article order. Obtain the source data under
its dataset terms before running these stages.

The entrypoints are in `scripts/`, with preparation details in
`scripts/README.md`. The frozen full-catalogue job is
`configs/model-setup/qwen3-vl-full-catalog-embeddings-r2.json`. Its preflight
checks the inputs before inference, and the generator supports resuming an
interrupted run. The accepted catalogue has 12,109 rows and two
2,048-dimensional vectors per row.

Once the catalogue and matrices are prepared, you can check the interface with
simulated plans and query vectors

```sh
.venv/bin/python scripts/serve_styleos.py --fake --port 8781
```

Visit `http://127.0.0.1:8781/` in your browser. This mode exercises the application
flow with real catalogue assets and simulated inference.

The tested live setup uses Apple Silicon, Metal and the pinned
Qwen3-VL-Embedding-2B checkpoint. Install the optional model dependencies with

```sh
uv sync --locked --extra local-model
```

Style and occasion searches also need an OpenAI API key with access to the
configured planner, `gpt-6.1-terra` with low reasoning effort. On macOS, the
included helper prompts for the key, stores it in Keychain and passes it to the
server process

```sh
sh scripts/with_openai_key.sh save
sh scripts/with_openai_key.sh run .venv/bin/python scripts/serve_styleos.py
```

Visit `http://127.0.0.1:8780/`. The desktop layout keeps the search area compact
and shows ten results in two rows for recording the demo.

## How search works

The search box routes recognized garment requests directly to local retrieval.
Qwen encodes the request, and the ranker compares it with the catalogue's image
and text embeddings. Product types, explicit colours and selected description
checks narrow the eligible products.

For a style or occasion, the hosted planner produces four to six garment, shoe
or accessory searches with catalogue types and English product descriptions.
Each search runs through local retrieval. The application interleaves the lists,
removes repeated article IDs and applies the current attribute corrections before
returning up to ten products. If the planner cannot resolve a reference, it can
return a clarification message.

The planner receives the request and the available product-type vocabulary.
Product photos and embeddings stay local. The server records hosted responses,
token usage and estimated cost in a local ledger, and caches successful searches.
The current demo uses the planner's existing knowledge for references. Automatic
web lookup was explored in later experiments and is outside this release.

The results are individual product suggestions. Matching them into a complete
outfit, checking stock and evaluating personal taste would each require further
work. Preference profiles built from likes and dislikes exist in the research
code, while the public demo evaluates the query on its own.

## Evaluation

The current release has a small metadata audit and recorded timing measurements.
Eight direct searches check product type, colour and selected description fields.
Three additional style requests check completion, local retrieval latency and
planner usage. The measurements below were recorded on 30 November 2026 against
12,109 catalogue articles.

| Check | Recorded result |
| --- | --- |
| Metadata compliance in eight direct searches | 71 of 71 returned articles met the rules |
| Requests returning products | 11 of 11 |
| Median local direct-search latency, eight requests | 3.46 s |
| Median local style-search latency with a saved plan, three requests | 3.64 s |
| Median original planner-call latency, three calls | 4.27 s |
| Mean estimated API cost per original style plan, three calls | USD 0.00164 |

The metadata audit is useful for catching the wrong garment type or colour.
Its criteria overlap with the filters applied during retrieval, so the perfect
compliance score provides limited evidence about the quality of the ranking.
Selecting matching catalogue records in article-ID order, using the audit's
metadata rules, reproduces its precision and recall scores without embeddings.

I originally reported mean Recall@5 of 37.65% and Recall@10 of 57.45% for those
eight requests. The latter equals their average ceiling under a ten-result cap.
Those calculations are valid for the defined relevance sets, but I removed them
from the headline table because they mainly reflect how many matching products
each query has. A useful first page of clothing suggestions needs additional
judgments about the products and their order.

The latency measurements cover in-process search, excluding HTTP, image loading
and browser rendering. Style-search timing reuses a saved plan. The original
planner timing is recorded separately. API costs use the token rates recorded
for the experiment and exclude hardware, electricity and catalogue preparation.
Returning products also leaves their suitability for the requested style open
to review.

The fixed requests and rules are in
`configs/evaluation/studies/portfolio-eval-cases.json`. With the prepared catalogue
and matrices available, this command exercises the evaluation flow with simulated
inference and writes a new report

```sh
.venv/bin/python scripts/evaluate_portfolio_demo.py --fake --output data/derived/evaluation/portfolio-preview.json
```

A live local replay requires the matching saved planner ledger and Qwen
checkpoint. The public repository includes the evaluation code and case
definitions. Original generated reports and human annotations are local research
records.

### Extending the evaluation

The next benchmark should cover ordinary garment, occasion and style requests,
with explicit expectations written before examining the results. I would report
how many of the first five products are clearly relevant, whether explicit
constraints are respected, and how many defining features of the request survive
into the final ten. Each product judgment should use its photo and source
metadata, with an explicit unknown label for properties the evidence cannot
establish.

For diagnosis, the same request needs a trace through expansion, eligible
products, candidate ranking and final selection. Candidate recall is useful when
there is a separately judged set of catalogue references, with coverage of that
reference set reported alongside it. Plan judgments should also be checked
against the original request, since good retrieval can faithfully execute a weak
plan.

A 30-query pilot, split into development and a reserved comparison set, would be
a manageable next step. It should include a simple baseline, blinded judgments,
human checks of any LLM judge, and fresh end-to-end timings with cache state
recorded. This is the proposed follow-up evaluation. Its results have yet to be
measured.

## Project history

### Choosing a catalogue

I started with Amazon Fashion and also considered GLAMI. Reviewing sample images
changed the direction. H&M offered more consistent product photography and a
selection that better suited the style queries I wanted to explore. I narrowed
the scope to menswear, including accessories, and kept each article/colourway as
a separate result because colour matters in retrieval. Missing images and the
exclusion of underwear reduced the usable catalogue to 12,109 articles.

### Making local inference practical

Qwen3-VL-Embedding-2B let me represent images and descriptions in the same vector
space while running locally. The first feasibility run exceeded the memory
budget on a 24 GB Mac. Reducing the visual input budget and processing one item
at a time made the catalogue job manageable. I settled on 256 visual tokens per
image after quality and resource comparisons, retaining the native
2,048-dimensional embeddings. The quality sample left statistical uncertainty
around that resolution choice, which I treated as an operating trade-off.

I also compared metadata representations. A compact document built from useful
source fields avoided much of the internal taxonomy noise in the full catalogue
record. The generated matrices carry manifests, row IDs and checksums so their
alignment can be checked before retrieval.

### Testing text, images and fusion

I compared text-only retrieval, image-only retrieval and combinations of the two
using blinded human relevance judgments. An image-heavy reciprocal-rank fusion
won on Development. On twelve held-out Test queries, text-only scored 0.8848
mean nDCG@10, image-only 0.8590 and the selected fusion 0.8478. That experiment
gave me no evidence of a general fusion improvement, and I left the Test result
as recorded.

The later application uses a separate typed-search pipeline with standardized
text/image scores and attribute checks. The earlier Test scores describe that
frozen retrieval comparison. The table above measures the shipped demo.

### Adding query expansion

Direct embeddings struggled with requests whose meaning needed translating into
clothing details. I tried local parsers and planners, then compared hosted
planners. The current demo uses Terra to produce a structured set of product
searches while keeping catalogue ranking local. Product descriptions are written
in English to match the retrieval setup. Persistent response records make it
possible to replay a plan and examine ranking changes independently.

### Learning to evaluate each layer

A plausible search plan can still miss a defining garment, and a good garment
query can still retrieve a poor match. I started separating expansion coverage,
product eligibility, ranking and final list selection in the audits. Controlled
replays held plans and query vectors fixed so I could identify where an expected
item disappeared. LLM-assisted judgments helped review plans against explicit
criteria, while product photos and human review exposed errors in both the
retrieval results and the evaluation proxies.

Several attempts were left out. A local multimodal reranker was too slow for the
interactive path under the measured setup. Deeper candidate lists recovered more
reference items without necessarily improving the visible ten. More elaborate
prompts also produced mixed results. The useful changes were often narrower,
such as checking descriptions to distinguish padded gilets from suit waistcoats
or testing an attribute correction against existing control queries.

### Returning to a usable demo

Later experiments added web lookup for unfamiliar people and styles. They also
exposed a harder problem of source selection. A description of someone's beach
clothes could be accurate for that appearance and still give a poor answer to a
general request for their style. Further changes introduced regressions in
previously useful searches, so I restored the earlier demo and kept those
experiments as research history.

The release builds on that restored version. The final interface work focused
on presenting the query and catalogue results clearly, with a compact desktop
layout for the recording. Broader style coverage, representative web evidence
and combined query/profile evaluation remain open questions.

---

StyleOS is an independent research project. The H&M name and wordmark identify
the source catalogue. The wordmark vector is credited to Afrank99 on
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:H%26M-Logo.svg).
