# Frozen configurations

Model and pipeline contracts with a `content_checksum` field validate their
canonical content at load time. The `evaluation/studies/` directory contains
the query sets, rubrics and other inputs used by the experiment scripts.

## Active inputs

- `catalog/hm-menswear-retrieval-admission-r1.json` excludes Underwear from the
  image-and-metadata eligible catalog.
- `model-setup/qwen3-vl-embedding-2b-r3.json` is the accepted local encoder setup.
- `model-setup/qwen3-vl-local-feasibility-r3.json` and
  `qwen3-vl-feasibility-workload-r3.json` reproduce the accepted memory-safe
  feasibility run.
- `model-setup/qwen3-vl-full-catalog-embeddings-r2.json` is the only executable
  official full-catalog job.
- `evaluation/hm-menswear-query-fusion-evaluation-r1.json` is the active frozen
  Development/Test query protocol.

## Completed pilot evidence

The resolution, text-retrieval and query-fusion pilot configurations are retained
because they reproduce decisions used by the active baseline. The executable full-catalog configuration is revision r2.

Generated outputs are intentionally ignored. A config is not evidence by itself;
acceptance also requires its published manifest, row IDs and checksums.
