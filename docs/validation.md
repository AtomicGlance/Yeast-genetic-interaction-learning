# Validation record

## Current assessment

**Engineering artifact: ready to share. Scientific findings: require a full
registered run, external annotations, and sensitivity analysis.**

Validation updated: 2026-07-24.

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

## Official-data smoke test

The earlier compatibility run used the May 2016
`SGA_NxN_clustered.cdt` file:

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

That reduced 20-component, five-epoch run predates the strict shared holdout
implementation. It demonstrates file compatibility and computational
feasibility only; its model metrics are not presented as current
out-of-sample evidence.

## Remaining blockers for biological claims

1. Run the documented 50-component, nine-latent configuration to convergence
   on the official data with the new strict split.
2. Compare multiple component counts, latent dimensions, missingness
   strategies, and training seeds.
3. Supply a versioned Gene Ontology or pathway annotation and report corrected
   enrichment results with known-complex controls.
4. Compare the embedding with a published interaction-profile similarity
   matrix or another accepted external biological benchmark.
