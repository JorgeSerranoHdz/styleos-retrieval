# Experiment commands

Scripts are thin reproducible entrypoints over `src/styleos`. They are grouped
here by the stage they implement; generated artifacts stay under ignored `data/`
paths.

## Catalog preparation

- `build_hm_catalog.py`: normalize source CSV records into canonical products.
- `acquire_hm_images.py`: acquire and validate one primary image per product.
- `build_hm_metadata_documents.py`: publish the original source-complete metadata
  artifact and the image/text eligible set used by historical preparation stages.
- `build_retrieval_admitted_set.py`: apply the explicit use-case admission policy.
- `build_retrieval_metadata_documents.py`: publish `compact_core` documents in
  exact retrieval-set order.
- `run_bonsai_expansion_retrieval.py`: compare raw Development queries with their
  source-bound Bonsai expansion text over the completed catalogue; publishes an
  inspection page only, never a baseline-selection metric.

## Completed research pilots

- Metadata representation: `audit_metadata_representations.py`.
- Local feasibility: `check_encoder_feasibility.py`.
- Visual input: `run_resolution_quality_pilot.py` and
  `derive_corrected_resolution_pilot.py`.
- Text retrieval: `prepare_text_retrieval_pilot.py`,
  `run_text_retrieval_pilot.py` and `evaluate_text_retrieval_pilot.py`.
- Query fusion: `run_visual_fusion_inputs.py`, `run_query_fusion_pilot.py` and
  `run_query_fusion_evaluation.py`.

These remain versioned because they explain and reproduce choices in the active
baseline. They are not the next command to run.

## Completed full-catalog embedding stage

`generate_product_embeddings.py` is the resumable paired image/text generator.
Always run `preflight` first. Official execution accepts only revision r2, so an
obsolete job cannot silently load Qwen. `generate_development_query_vectors.py`
reuses compatible Development vectors and generates only the approved missing rows.
Once both artifacts are complete, `run_full_catalog_development_fusion.py` validates
their lineage and publishes the 42-condition Development inventory without loading
Qwen. `measure_full_catalog_development_pool.py` writes the conservative human-work
gate before any annotation interface is created. After that gate,
`prepare_full_catalog_development_annotation.py` validates the measured pairs and
their images, then writes the origin-blind human-review bundle.

## Reranking

`run_reranker_development.py preflight` verifies the accepted 12,109-product
matrices, the sixteen Development vectors and the frozen candidate allocations
without downloading or loading Qwen. `fake` runs the same pipeline with a
deterministic test adapter; its output cannot create an annotation page.

`official` is reserved for the separately approved local
`Qwen3-VL-Reranker-2B` checkpoint. Once it succeeds,
`prepare_reranker_development_annotation.py` creates the origin-blind top-10 union
for human relevance review. The spent query-only Test is not used by either script.

`download_reranker_checkpoint.py` downloads exactly the pinned reranker revision
but does not construct it. Before `official`, run `check_reranker_feasibility.py`
with the `local-model` extra. It loads the checkpoint for exactly eight
query-product pairs, records time and process RSS, and publishes the smoke report
required by the official command.

## Quality checks

Use `run_quality_checks.py` instead of launching Pyright directly. It scopes type
checking to project code, applies a hard timeout and cleans up its child process
group on normal interruption.

## Cultural routing and reader diagnostics

`run_cultural_routing.py` compares the demo, routing alone and source-conditioned
planning for one request. `run_cultural_routing_batch.py` executes a frozen query
manifest and publishes the paired photo review. Replay uses captured sources and
does not perform web searches. `capture_assisted_sources.py` records pages selected
by an assisted chat search; that acquisition is not autonomous Python search.

`compare_cultural_readers.py` compares the same ten spent Development packets with
the default Bonsai or a checksum-pinned `--model-config`. Run `--fake` first.
`--schema` imposes the reader's existing JSON contract at generation time. Run the memory preflight before loading a local model.

`--prompt FILE` records and sends an experimental reader prompt while preserving
the default when omitted. For a fixed-model prompt comparison, build the review
with `--contrast prompt`; it requires equal cases, schemas, model configuration,
runtime controls and core/runner signatures. The original model contrast remains
the default and requires equal prompts.

`review_cultural_readers.py build --output REVIEW --model NAME=RUN --model NAME=RUN`
creates a masked packet and a separate model key. Fill `assistant-votes.json`
using only the packet, then run `evaluate --output REVIEW`. Evaluation seals the
votes, verifies source hashes and opens model labels. Explicit abstentions and
plans rejected by the validator are reported separately. Fake runs are excluded.


## Experiment inputs

Frozen query sets and ranking rubrics are in `configs/evaluation/studies/`.
Historical replays also need the corresponding local outputs under
`data/derived/evaluation/`. For the R16–R19 research runs, the original
source evidence, signed-off protocols and rubric correction are local inputs
under `docs/audit/`. The R25 judgment audit likewise reads local annotations.
The interactive demo and portfolio evaluation do not use those private records.
