# Multi-granularity-Fuzzy-Graph-Representation

Experiment code for **Multi-Granularity Fuzzy Graph Representation (MG-FGR)**.

MG-FGR constructs a fuzzy similarity graph, computes its max-min transitive closure, extracts multi-granularity lambda-cut partitions, and fuses the corresponding single-granularity indicator vectors into a traceable representation. The experiments cover Dermatology, Iris, Wine and Breast Cancer Wisconsin (Diagnostic).

## Reproduce the four-dataset study

Run these commands from the repository root after installing the pinned dependencies.
The three additional datasets are bundled with scikit-learn 1.8.0. See the
study notes in `extended/README.md` for sources, loading details and record formats.

```bash
python -m unittest discover -s tests -v
python verify_results.py
python extended/boundaries.py
python extended/run.py --verify
```

The extension contains 6,600 fits across 38 selected layers, five weighting
rules, one or ten starts and 50 seeds per configuration. It also checks exact
recovery and compares three decoders on the same 240 matrix perturbations.
The reciprocal-rule decoder reconstructs each weight from the recovered
partition and needs no supplied weight list. Neighbour selection excludes
self by row index, retaining distinct duplicate observations such as Iris
rows 101 and 142 (zero-based). To repeat the fits, run
`python extended/run.py` in a copy of the repository. This replaces the
saved summaries, per-seed metrics and label arrays.

- Tables 2, 4 and 5 use `extended/results/summary.json`. The full ablation
  covers **all nine Dermatology layers**. See `extended/results/runs.csv`
  and `extended/results/labels.npz` for individual runs.
- Table 3 and Figures 2–7 use the Dermatology records and graphics at the
  repository root. The earlier three-cut comparison in `results/ablation.json`
  and its ranking in `results/verification.json` refer only to that subset.
  Some configurations overlap with the extension.

## Repository Contents

- `mgfgr.py`: core MG-FGR implementation, including affinity construction, max-min closure, lambda selection, multi-granularity fusion, and clustering metrics.
- `run_section5_2.py`: main experiment script for the Dermatology case study, baseline comparison, single-granularity ablation, interpretability analysis, robustness analysis, and sensitivity to the neighbor count `k`.
- `redraw_mgfgr_figures.py`: script for regenerating the illustrative MG-FGR figures used in the manuscript.
- `data/`: cached public UCI datasets used by the loaders. The main manuscript experiment uses `dermatology.data`.
- `figures/`: generated figures.
- `tables/`: generated LaTeX tables.

## Installation

Use the repository root for a Git checkout. In the journal supplement,
run the original Dermatology commands inside `code/` and the
`python extended/...` commands from its parent. See `START-HERE.txt`
in the supplement for the complete sequence.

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

## Journal files

The separate journal supplement includes the manuscript generator and
`START-HERE.txt`. To rebuild the manuscript, extract the supplement and
the LaTeX source archive into the same directory and follow those instructions.
