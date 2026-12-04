# Changelog

All notable changes to Eris are recorded here. Versions follow
[Semantic Versioning](https://semver.org/).

## Unreleased

### Fixes

- `feature_table` says that atom-level representations without a structure-level vector (`atom_point_cloud`) cannot be tabulated, instead of suggesting `--pool`, which needs residue granularity.
- Messages about a representation that cannot be tabulated no longer start with a sample id, which made them read as a problem with that structure.

## 0.3.1

### Fixes

- The `eris features` provenance sidecar records the table's `n_rows` and `n_cols` (features, without the id), like the other tools.

## 0.3.0

### Features

- `eris features --pool MODE` (and `feature_table(pool=...)`) pools each artifact's `node_attr` before tabulating, so point clouds and graphs can be tabulated from the CLI. It excludes `--source`.
- `feature_table` errors say when a representation (distogram, contact map, voxel grid) has no per-node features to pool, and point to `--pool` otherwise.

## 0.2.0

### Breaking changes

- `eris batch encode`, `batch embed` and `batch from-folder` exit `3` when any row fails (they exited `0`, so an orchestrator saw a run with no artifacts as a success). The results file and the provenance sidecar are still written first, and the message on stderr names the results file.
- New `--allow-failures` (also accepted in `--config`) restores exit `0` for partial results, but a run where every row fails still exits `3`.

### Fixes

- Supports typer 0.28 and later (`--config` and `validate-config` used option internals that typer 0.28 removed, failing with `'TyperOption' object has no attribute 'type'`). typer 0.27 still works.

## 0.1.0

First public release, published on PyPI as `erislib`.

- Ten explicit representations from PDB/mmCIF: atom and residue point clouds, atom and residue k-NN graphs, residue contact graphs, distograms, contact maps (plain and binned) and residue voxel grids, with configurable residue, edge and graph features.
- GearNet-Edge residue and structure embeddings (`eris.embed`, optional extra `erislib[gearnet]`) with automatic, SHA-256-verified download of the official checkpoint.
- `StructureArtifact` persistence (`meta.json` plus `data.npz`) with schema validation, provenance and a content-addressed cache.
- `batch_encode` and `batch_embed` over CSV/JSONL manifests or Polars DataFrames, with resume and per-row failure records; `pack` indexes artifacts for `ErisFolderDataset`.
- `feature_table` collects structure-level vectors (GearNet global embeddings, pooled features, graph statistics) into an `id` + features Polars DataFrame for tabular models.
- Export with `to_torch` and `to_pyg` (optional extra `erislib[pyg]`), and residue pooling with `pool`.
- The `eris` CLI, with documented exit codes. `--config PATH` on `encode`, `embed`, `batch`, `features` and `export` reads option values from a YAML or JSON file (defaults < file < flags); `eris validate-config` and `eris.validate_config` check such a file without reading structures.
- Every successful CLI run writes `<output>.provenance.json` next to the output, following the shared ecosystem CLI contract.
