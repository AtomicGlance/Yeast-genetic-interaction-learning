# Validation record

## Overall assessment

**Engineering artifact: ready to share. Scientific analysis: share only with
caveats until the full configuration and biological validation are complete.**

Validation date: 2026-07-23.

## Automated checks

- `python -m unittest discover -s tests -v`: passed.
- Synthetic CDT parsing, mask retention, SVD, VAE, and clustering: passed.
- Tutorial notebook: eight of eight code cells executed; zero error outputs.
- Final notebook assertion: `All deterministic tutorial checks passed.`

## Official-data smoke test

Source: Cell Map May 2016 `SGA_NxN_clustered.cdt`.

Configuration:

- randomized SVD components: 20;
- VAE input dimensions: 20;
- VAE latent dimensions: 5;
- VAE epochs: 5;
- clusters: 5;
- 2D projection: PCA;
- random seed: 42.

Observed preparation metrics:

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

Observed SVD smoke-test metrics:

| Check | Result |
|---|---:|
| Captured squared-matrix energy (20 components) | 16.08% |
| RMSE on observed cells | 0.04084 |
| RMSE on all zero-imputed cells | 0.03914 |

The full VAE and clustering path completed and produced a finite
3,608 × 5 latent matrix. Its five-epoch loss and clusters are deliberately not
reported as scientific findings because this run tests compatibility and
scalability, not model selection or biological validity.

## Remaining blockers for biological claims

1. Run the documented 50-component/9-latent configuration to convergence and
   compare multiple seeds.
2. Compare against linear and simple clustering baselines.
3. Test cluster stability and sensitivity to missing-value treatment.
4. Perform pathway or Gene Ontology enrichment with multiple-testing control.
5. Compare embeddings with the published interaction-profile similarity
   matrices or another accepted biological benchmark.

