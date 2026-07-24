# Methodology and analysis contract

## Research question

Can high-dimensional quantitative genetic-interaction profiles be represented
in a smaller space that preserves reproducible structure and supports
exploratory grouping of yeast query mutants?

## Source and preparation

The pipeline targets the May 2016 Cell Map Clustered Data Table, especially
`SGA_NxN_clustered.cdt`. It validates the six CDT header records, parses query
and array metadata separately, converts epsilon scores to `float32`, and saves
an observation mask before replacing missing cells with zero.

Zero is the neutral genetic-interaction baseline. Its use for imputation is a
modeling assumption, not evidence that an unobserved interaction was measured
as neutral.

## Evaluation split

A deterministic split partitions whole query profiles into training and
validation sets. It is created before model fitting and reused by every stage:

1. SVD loadings are fit on training query profiles only.
2. Validation profiles are projected onto those fixed loadings.
3. Feature scaling is estimated from training SVD scores only.
4. VAE optimization uses training queries and checkpoint selection uses
   validation queries.

This prevents held-out query information from entering the representation or
scaler. It tests transfer to unseen query profiles, not causal or
cross-experiment generalization.

## Randomized SVD

For the training matrix \(X_{train}\):

\[
X_{train} \approx U_k \Sigma_k V_k^T
\]

All query profiles are transformed with \(XV_k\). The implementation is
uncentered because epsilon zero has a meaningful neutral interpretation.
Reported energy is explicitly referenced to the training matrix.

## VAE and linear baseline

The beta-annealed VAE operates on standardized SVD scores and retains the
checkpoint with the lowest validation objective. A standardized PCA model of
the same latent dimension is fit on the identical training split and scored on
the identical validation split. This makes nonlinear-versus-linear
reconstruction comparisons auditable.

## Masked-entry reconstruction

The pipeline samples observed interaction cells within training queries,
removes them before a separate SVD fit, and reports RMSE on those hidden values.
A zero-prediction RMSE is included as a neutral baseline. This test complements
the profile holdout by asking whether local observed entries can be recovered.

## Clustering and robustness

K-means is applied to VAE posterior means. Pairwise adjusted Rand index across
multiple K-means seeds quantifies assignment stability. UMAP provides an
exploratory view, with deterministic PCA as a fallback.

## Optional functional enrichment

When the caller supplies named annotation sets, each cluster is tested for
over-representation with a one-sided hypergeometric test. Benjamini-Hochberg
correction controls false discovery rate across all cluster/set tests. The
annotation path and test counts are recorded; the repository does not bundle or
imply a biological annotation source.

## Claims policy

Allowed after a named successful run:

- matrix dimensions, coverage, and missingness;
- out-of-sample SVD and VAE reconstruction diagnostics;
- masked-cell and linear-baseline results;
- cluster membership and stability;
- enrichment statistics tied to a documented annotation source.

Not allowed without additional evidence:

- clusters are biological pathways;
- the VAE identifies mechanisms or causality;
- one dataset or random seed establishes generalization;
- visual separation alone establishes functional relevance.
