# Multi-granularity-Fuzzy-Graph-Representation

Experiment code for **Multi-Granularity Fuzzy Graph Representation (MG-FGR)**.

MG-FGR constructs a fuzzy similarity graph, computes its max-min transitive closure, extracts multi-granularity lambda-cut partitions, and fuses the corresponding single-granularity indicator vectors into a traceable representation. The experiments reproduce the real-world disease-subtyping study and the manuscript figures/tables.

## Repository Contents

- `mgfgr.py`: core MG-FGR implementation, including affinity construction, max-min closure, lambda selection, multi-granularity fusion, and clustering metrics.
- `run_section5_2.py`: main experiment script for the Dermatology case study, baseline comparison, single-granularity ablation, interpretability analysis, robustness analysis, and sensitivity to the neighbor count `k`.
- `redraw_mgfgr_figures.py`: script for regenerating the illustrative MG-FGR figures used in the manuscript.
- `data/`: cached public UCI datasets used by the loaders. The main manuscript experiment uses `dermatology.data`.
- `figures/`: generated figures.
- `tables/`: generated LaTeX tables.

## Installation

Run the commands below from the `code/` directory. Run the two verification
commands before regenerating outputs to check the supplied records.

Create a Python environment and install the dependencies:

```bash
pip install -r requirements.txt
```

The submission results were regenerated with **Python 3.12.7 on Windows**, using
the exact package versions in `requirements.txt`. The entry point limits BLAS
and OpenMP thread pools to one thread. `results/environment.json` records the
runtime, libraries, thread pools, random seeds, and SHA-256 hashes of the code
and input data. Version and numerical-library differences can affect tie
handling in the coarse and near-singleton representations.

## Reproducing the Main Experiments

Run:

```bash
python run_section5_2.py
```

The script will:

1. load the Dermatology dataset,
2. construct the locally scaled mutual-kNN fuzzy graph,
3. compute the max-min transitive closure,
4. select lambda-cut granularity levels,
5. build the MG-FGR representation,
6. compare against classical clustering baselines,
7. run single-granularity and weighting ablations,
8. generate interpretability, robustness, and `k`-sensitivity figures.

The ablation also includes `Closure rows`: k-means applied directly to the rows
of the same max-min closure, under the same 50 seeds and one initialization.

Outputs are written to:

- `figures/`
- `tables/`
- `results/`: full-precision summaries, labels and metrics for every seed or
  perturbation draw, selected layers, sample paths, and environment provenance.

The main and ablation evaluations use seeds 0–49 with one k-means
initialization per seed. Spectral label assignment uses ten initializations.
Feature perturbations use one RandomState(2026) stream, five noise levels,
20 draws per level, and ten k-means initializations with seed 2026 per draw.
Standard deviations use `ddof=1`. The plotting and table scripts use the same
in-memory results saved in these JSON files.

## Verify the construction

```bash
python -m unittest discover -s tests -v
python verify_results.py
```

The checks cover the one-block endpoint, duplicate cut partitions, unsorted
thresholds, both six-object examples, and recovery of every selected layer.
Fusion sums each **distinct partition once**, including the one-block layer.
The convergence test for fuzzy c-means checks that the last update is used for
hard assignments. The verifier reruns all 50 fuzzy c-means seeds and compares
all nine decoded layers with connected components of the thresholded graph.
For Figure 3, use the full-precision cutoffs in `results/selected_layers.json`.
The three decimal places on the plot are for display only.

## Reproducing the Illustrative Figures

Run:

```bash
python redraw_mgfgr_figures.py
```

This regenerates the small hand-computable illustrative figures in `figures/`,
including `fig7_nested_partitions.pdf` used by the manuscript. The displayed
matrix is computed by the core fusion function.

## Notes on Data

The main case study uses the Dermatology dataset from the UCI Machine Learning Repository. The script first looks for a cached local copy in `data/`; if it is not present, it attempts to download the dataset and cache it locally.

## Citation

If you use this code, please cite the associated manuscript:

```text
Multi-Granularity Fuzzy Graph Representation with Exact Partition Recovery.
```

The final bibliographic information can be added after publication.

## Regenerate the manuscript from these records

When the manuscript source archive and this reproducibility archive are
extracted into the same directory, the sibling `revision_tools/` directory
contains the generator used for the submission. Run these commands from the
common parent of `code/` and `revision_tools/`.

```bash
python code/run_section5_2.py
python code/redraw_mgfgr_figures.py
python code/verify_results.py
python revision_tools/build_ijfis_manuscript.py
pdflatex multi-granular11.19.tex
pdflatex multi-granular11.19.tex
```

This refreshes the manuscript's tables, numeric commands and figure PDFs from
`code/results/`. Running the generator rewrites the manuscript to the archived
IJFIS revision, so retain later manual edits separately before regenerating.
