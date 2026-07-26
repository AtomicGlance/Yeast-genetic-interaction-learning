# Validation record

## Current assessment

**Engineering artifact and registered numerical results: ready to share.
Biological interpretation: requires external annotations and sensitivity
analysis.**

Validation updated: 2026-07-26.

## Automated checks

CI and the local test suite exercise:

- CDT parsing and observation-mask retention;
- a deterministic, disjoint query-profile split;
- SVD fitting on training queries with out-of-sample transformation;
- train-only VAE scaling and explicit validation indices;
- a standardized PCA validation baseline;
- masked observed-cell reconstruction;
- K-means stability across seeds;
- enrichment statistics and bounded BH-adjusted q-values.

The synthetic CLI smoke test also asserts that the manifest records held-out
query profiles and masked observed cells.

## Registered official-data run

Source: Cell Map May 2016 `SGA_NxN_clustered.cdt`.

SHA-256:
`10e82acc42fe66416111cfecd7b62040c284664741df15bd2c3d95f7f410bd9c`.

| Check | Result |
|---|---:|
| Query profiles | 3,608 |
| Array features | 3,892 |
| Matrix cells | 14,042,336 |
| Observed cells | 12,698,939 |
| Observed fraction | 90.43% |
| Zero-imputed missing cells | 1,343,397 |
| Observed epsilon range | -1.162 to 0.877 |
| Observed epsilon mean | -0.00391 |
| Training query profiles | 2,886 |
| Held-out query profiles | 722 |
| Train-fit SVD components | 50 |
| Captured training-matrix energy | 26.60% |
| Masked observed cells | 507,663 |
| Masked-cell RMSE | 0.04044 |
| Zero-prediction baseline RMSE | 0.04476 |
| Mean pairwise cluster ARI | 0.589 |
| Minimum pairwise cluster ARI | 0.430 |

The VAE stopped after 21 of 50 configured epochs because validation loss did
not improve within the patience window. Twelve-cluster K-means solutions were
compared across four seeds. Cluster sizes ranged from 9 to 680 profiles,
indicating that the candidate partition is neither uniformly sized nor stable
enough to present as a biological module map.

The full method, exact command, environment, result table, and interpretation
are recorded in `docs/official_data_analysis.md`. Compact result files are
versioned under `results/official_cellmap_2016/`; the source matrix and large
derived arrays remain untracked.

## Remaining blockers for biological claims

1. Compare multiple component counts, latent dimensions, missingness
   strategies, and training seeds.
2. Supply a versioned Gene Ontology or pathway annotation and report corrected
   enrichment results with known-complex controls.
3. Compare the embedding with a published interaction-profile similarity
   matrix or another accepted external biological benchmark.
