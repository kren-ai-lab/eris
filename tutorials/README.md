# Eris tutorials

These six Jupyter notebooks teach Eris 0.3.1 using three bundled PDB snapshots. Run them in order for a guided path; each notebook also runs independently. The `examples/` directory contains shorter marimo workflows for development and CI.

| # | Notebook | Objective | Requirements and prerequisites |
| --- | --- | --- | --- |
| 01 | [Structure representations](01_structure_representations.ipynb) | Discover explicit encoders, create a residue cloud, inspect and reload an artifact | Eris core; 1CRN in `data/` |
| 02 | [Atom and residue views](02_atom_and_residue_views.ipynb) | Compare atom and residue clouds, AAIndex1, prediction confidence, and aligned external values | Eris core, IPython, Matplotlib; 1CRN and AF-P69905 in `data/` |
| 03 | [Geometry and graphs](03_geometry_and_graphs.ipynb) | Compare distances, contact graphs, kNN graphs and their actual edges | Eris core, IPython, Matplotlib; 1CRN in `data/` |
| 04 | [Matrices and grids](04_matrices_and_grids.ipynb) | Compare binary, continuous and binned matrices with a voxel volume | Eris core, Matplotlib; 1CRN in `data/` |
| 05 | [Batch encoding and export](05_batch_encoding_and_export.ipynb) | Use a Polars manifest, inspect batch results, pool, pack, tabulate and optionally export to Torch/PyG | Eris core, IPython; 1CRN and 1AQ2 in `data/`; `gearnet` and `pyg` extras for optional exports |
| 06 | [Learned representations](06_learned_representations.ipynb) | Run GearNet-Edge node, global and batch inference | Eris `gearnet` extra, verified official checkpoint; 1CRN and AF-P69905 in `data/` |

## Setup and execution

Use Python 3.11–3.14. From the Eris checkout, install Eris and a Jupyter frontend with its Python kernel in the same environment. Eris's core installation includes Polars, NumPy, Biotite, Gemmi and AAIndex1:

```bash
python -m pip install -e . jupyterlab ipykernel
```

Tutorials 02–04 plot figures and additionally require Matplotlib. Tutorials 02, 03 and 05 import IPython, which is installed with `ipykernel`:

```bash
python -m pip install matplotlib
```

Tutorial 05 runs its native Eris workflow with the core installation. Its optional `to_torch()` section requires PyTorch (`gearnet` extra); its optional `to_pyg()` section requires PyTorch Geometric (`pyg` extra, which also installs PyTorch). Tutorial 06 requires the `gearnet` extra for real GearNet-Edge inference. Install only the extras for the sections you plan to run:

```bash
python -m pip install -e '.[gearnet]'  # Tutorial 05 Torch export and Tutorial 06
python -m pip install -e '.[pyg]'      # Tutorial 05 PyG export
```

See the [development guide](../DEVELOPMENT.md) for the repository's `uv` workflow. Open notebooks from the repository root or `tutorials/` with a kernel using that environment. Each notebook prepends the local checkout to `sys.path` and prints `eris.__version__` and `eris.__file__` so you can verify the imported package. Each run writes to a new, ignored `.cache/eris_runs/<run-id>/` directory in the repository root. Outputs from an earlier execution do not collide with a fresh run. Notebook outputs are cleared in the committed files.

## Input snapshots and attribution

| File | Source and interpretation | SHA-256 |
| --- | --- | --- |
| [1CRN.pdb](data/1CRN.pdb) | [RCSB 1CRN](https://www.rcsb.org/structure/1CRN), experimental crambin, model 0 chain A | `42199a30a0701864a2a5cc76cd7f35cc544cd0e65fbcf63e03c166543249b811` |
| [1AQ2.pdb](data/1AQ2.pdb) | [RCSB 1AQ2](https://www.rcsb.org/structure/1AQ2), experimental phosphoenolpyruvate carboxykinase, model 0 chain A | `b6ce8c5b6dce295463712a3069aa773ef3919c3d1fa34f1a7b6feaa8a0f8949b` |
| [AF-P69905-F1-model_v6.pdb](data/AF-P69905-F1-model_v6.pdb) | [AlphaFold DB P69905](https://alphafold.ebi.ac.uk/entry/P69905), predicted human hemoglobin α, model v6 | `d9d7ad4607164de17b65767b467d366909d74f96df5176ee368a9a515aaa1911` |

The two RCSB snapshots were retrieved on 2026-10-18; see the [wwPDB usage policy](https://www.wwpdb.org/about/usage-policies). The prediction comes from AlphaFold DB; its [FAQ](https://alphafold.ebi.ac.uk/faq) explains that pLDDT is stored in the PDB B-factor field and gives its CC BY 4.0 attribution. Experimental B factors in 1CRN are **not** pLDDT. Tutorial 02 derives an illustrative external feature NPZ from 1CRN Cα B factors during execution; it is not a bundled dataset or an embedding.

## GearNet-Edge checkpoint

Tutorial 06 needs the official `mc_gearnet_edge.pth` from [Zenodo record v2](https://zenodo.org/records/7723075), SHA-256 `6dc11e2db6eff3c90f90672af227c647125adb7476de18a2bb860457bdb598ec` (80,700,937 bytes). The checkpoint is not included in Eris. On first execution without a cached checkpoint or a local file, Eris downloads it from its registered official HTTPS URL, so internet access is required. Eris verifies its SHA-256 and caches the file. For offline use, set `ERIS_GEARNET_CHECKPOINT` to the path of an already downloaded official file before launching the notebook; Tutorial 06 passes it as `checkpoint_path`. The model runs on CPU in fp32.

## Interpreting outputs

Native artifacts contain `meta.json` plus `data.npz`. `StructureArtifact.load(path)` validates both strictly. A graph's `edge_index` records geometric topology under its selected rule, not chemical bonds. A binned matrix loses exact distances; a voxel grid maps positions to spatial cells. GearNet-Edge vectors are learned features whose dimensions lack the individual labels of explicit features. See [artifact schema](../docs/artifact_schema.md), [representation defaults](../docs/representation_defaults.md), and [GearNet-Edge backend](../docs/gearnet_edge_backend.md) for contracts.
