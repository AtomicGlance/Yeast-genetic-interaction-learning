# Methodology and analysis contract

## Research question

Can high-dimensional quantitative genetic-interaction profiles be represented
in a smaller space that preserves reproducible structure and supports
exploratory grouping of yeast query mutants?

## Source data

The pipeline targets the May 2016 Cell Map Clustered Data Table files,
especially `SGA_NxN_clustered.cdt`. A CDT contains six metadata columns,
six header/weight rows, and a rectangular numeric block of epsilon scores.
The authoritative source is:

https://thecellmap.org/yeast/costanzo2016/

The repository does not redistribute the raw files.

## Preparation

1. Validate the expected CDT header records: `GID`, `AID`, `ORF`, `Name`,
   `Label`, and `EWEIGHT`.
2. Parse row and column strain metadata separately from the numeric matrix.
3. Convert epsilon scores to `float32`.
4. Save an observation mask before imputation.
5. Replace missing numeric cells with zero for the model input.

Zero is the neutral genetic-interaction baseline, but zero-imputation is a
modeling assumption rather than a claim that unobserved cells were measured as
neutral. The retained mask supports observed-cell diagnostics and later
sensitivity analyses.

## Randomized SVD

The epsilon profile matrix \(X\) is approximated by:

\[
X \approx U_k \Sigma_k V_k^T
\]

where \(k\) is user-configurable. Query-profile coordinates are
\(U_k\Sigma_k\), while rows of \(V_k^T\) describe array-feature loadings.
The implementation uses a fixed random seed and reports:

- singular values;
- fraction of total squared matrix energy captured by each component;
- cumulative captured energy;
- root-mean-square reconstruction error on all and observed cells.

The analysis is intentionally uncentered because epsilon zero has a meaningful
neutral interpretation. Centering can be added as a sensitivity analysis, but
it changes the question from interaction magnitude to deviation from the
average profile.

## Variational autoencoder

The VAE operates on standardized SVD query scores rather than on the full
matrix. With 50 SVD features and nine latent variables, it performs nonlinear
compression.

The objective per mini-batch is:

\[
\mathcal{L} =
\text{MSE}(x, \hat{x}) +
\beta \, D_{KL}\left(q_\phi(z|x)\,\|\,\mathcal{N}(0,I)\right)
\]

`beta` increases linearly from zero to one during a warm-up period. A
deterministic train/validation split across query profiles is used for
diagnostics. The best validation checkpoint is retained.

## Exploratory modules

K-means is applied to posterior-mean embeddings. UMAP creates a two-dimensional
view; PCA is used as a deterministic fallback if UMAP is unavailable. These
clusters are hypotheses, not validated functional modules.

Recommended biological validation:

1. Gene Ontology and pathway enrichment with multiple-testing correction.
2. Cluster stability across seeds, component counts, and latent dimensions.
3. Comparison with published interaction-profile similarity matrices.
4. Held-out interaction prediction or masked-entry reconstruction.
5. Inspection of known complexes and pathways as positive controls.

## Claims policy

Allowed after a successful run:

- the pipeline executed on a named dataset and recorded its dimensions;
- the reported SVD energy and reconstruction metrics;
- the reported VAE train/validation metrics;
- the number and membership of exploratory clusters.

Not allowed without additional evidence:

- clusters represent biological pathways;
- the VAE discovers causal mechanisms;
- low validation loss proves biological generalization;
- visual separation alone demonstrates functional enrichment.

