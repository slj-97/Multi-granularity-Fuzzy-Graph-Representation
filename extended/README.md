# Four-dataset study

Run from the directory containing extended/. In a Git checkout the dependencies
are in requirements.txt and the Dermatology attribution is in data/README.md.
In the journal supplement both are under code/.
The submission includes the experimental records. No network is used with the
bundled Dermatology data and the three datasets packaged with scikit-learn 1.8.0.

- Dermatology, Ilter and Guvenir (1998), https://doi.org/10.24432/C5FK5P.
- Iris, Fisher (1936), https://doi.org/10.24432/C56C76. Use sklearn.datasets.load_iris.
- Wine, Aeberhard and Forina (1992), https://doi.org/10.24432/C5PC7J. Use sklearn.datasets.load_wine.
- WDBC, Breast Cancer Wisconsin (Diagnostic), Wolberg et al. (1993), https://doi.org/10.24432/C5DW2B. Use sklearn.datasets.load_breast_cancer.

Use these loaders for reproducibility, since other copies can differ in corrections,
row order or class coding. The summary includes SHA-256 of scaled features and
labels (C order, little-endian float64 followed by int64). The original code uses
a local Gaussian scale at neighbour 7 and mutual edges, max-min closure,
and 15 geometrically spaced target block counts. Exact distance ties follow
NumPy's default argsort in the fixed input order. We exclude the row index
explicitly before taking seven neighbours. In particular Iris rows 101 and
142 (zero-based) are distinct objects at zero distance and are connected. Each dataset is clustered
as a whole with the known class count. Cluster agreement is descriptive.

## Records

- results/runs.csv has 6,600 rows. Each row is one seed (0 through 49) using
  one or ten k-means++ starts. For ten starts scikit-learn minimises inertia.
  ARI, NMI, FMI and Hungarian-matched ACC compare cluster labels with classes.
- results/labels.npz stores one prediction array per dataset_variant_starts.
  Each row is indexed by its seed and columns follow the original sample order.
- results/summary.json contains the block counts, full-precision thresholds,
  means, sample standard deviations and decoding outcomes. Raw denotes
  min-max scaled inputs and Closure denotes rows of the closed relation.
  L1 through Lr are individual cuts ordered from coarse to fine. p0, p0.5,
  p1, p1.5 and p2 denote weights equal to block count to the negative exponent.
  p1 is the original MG-FGR. The 6,600 runs include repetitions of some
  original configurations, so counts should not be added to legacy runs.
- Matrix perturbations use a stream per dataset, seeds 3900 through 3903 in
  the order above. At each b/delta of 0.24, 0.49 and 0.51, 20 symmetric
  noise draws are generated. Successes are counts of fully correct chains
  in the order [known weight list, gap decoder, reciprocal-rule decoder].
  See decoder_order, successes and trial_successes (20 binary triples per
  noise ratio). Each triple uses one common observation. The matrix
  is not clipped. Feature noise in the original study is a separate experiment.

## Recovery using the reciprocal rule

The generator decode_reciprocal(Y, bound) in mgfgr.py receives only the noisy
matrix and a bound on entrywise errors. The assumed unnormalised weight is
1/q for a layer with q blocks. Starting at a cumulative weight of zero, take
entries strictly greater than the cumulative weight plus the bound. Stop
when none pass. Count blocks in the recovered mask and add 1/q. Neither the
number of layers nor their weights are inputs. Each valid layer requires
quadratic time in the number of objects. Outside the certified range a
malformed mask, a missing or extra layer, or any membership mismatch is
scored as a failure. A decoder output alone does not certify correctness.

### Numerical contract

The decoder interprets Y and the supplied bound as binary64 values. It adds
each reciprocal to the bound as an exact rational. For the strict comparison
it uses the largest binary64 value at or below that rational threshold. This
gives exactly the same decision on every stored entry as rational comparison,
including equality. There is no added tolerance.

The bound must cover all errors relative to the mathematical sum, including
roundoff in encoding and storage. In the four runs without injected noise,
we supply the same bound of 1e-12 for encoding alone. For perturbed matrices
we use the stated b directly. The scorer checks both endpoints of the observed
range at each true level against the exact rational level in every trial.
The decoder has no access to these reference levels. The regression tests
cover rounding in both directions and exact equality at a threshold.

## Commands

- python extended/boundaries.py checks the three boundary collisions,
  component sizes and the row-distance identity on every pair for reciprocal weights.
- python extended/run.py --verify rebuilds each graph, checks recovery for every
  exponent, repeats the noise tests, checks input hashes and recomputes all four
  scores from each stored label vector. It checks overlap with the original study.
- python extended/run.py reruns all fits and replaces the three saved files.
  Use a copy to preserve the original records. Runtime depends on the hardware.
