# Learning structure in the yeast genetic interaction map

[![CI](https://github.com/AtomicGlance/yeast-genetic-interaction-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/AtomicGlance/yeast-genetic-interaction-learning/actions/workflows/ci.yml)

A reproducible bioinformatics pipeline for learning and testing compact
representations of quantitative yeast genetic-interaction profiles. It combines
strict query-level holdouts, randomized singular value decomposition (SVD), a
beta-annealed variational autoencoder (VAE), linear and masked-entry baselines,
cluster-stability analysis, and optional functional enrichment.

> The tutorial uses deterministic synthetic data. A separate registered run on
> the complete official Cell Map NxN matrix is published below. No biological
> pathway claim is made without an explicit annotation source.

![Official Cell Map latent-space clusters](assets/official_cellmap_clusters.png)

## Official-data result

The complete 3,608 × 3,892 Cell Map matrix was processed on 2026-07-26 with a
fixed query-profile holdout, 50 SVD components, a nine-dimensional VAE, and 12
candidate clusters.

| Check | Observed result |
|---|---:|
| Training / held-out query profiles | 2,886 / 722 |
| Observed matrix cells | 12,698,939 (90.43%) |
| Energy captured by 50 train-fit SVD components | 26.60% |
| Masked-cell RMSE | 0.04044 |
| Zero-prediction baseline RMSE | 0.04476 |
| Masked-cell RMSE improvement over zero baseline | 9.66% |
| Mean / minimum pairwise cluster ARI | 0.589 / 0.430 |
| Candidate-cluster size range | 9–680 profiles |

The reconstruction improves on the neutral zero baseline, but the modest
energy capture, moderate cluster stability, and highly uneven cluster sizes do
not support strong biological claims. The result is useful as validated model
evidence and as a clear boundary on what must be tested next.

See the [official-data analysis](docs/official_data_analysis.md), the
[validation record](docs/validation.md), and the machine-readable
[registered summary](results/official_cellmap_2016/summary.json).

## Analysis contract

The published NxN matrix is rectangular: rows are query mutant strains and
columns are array mutant strains. The pipeline preserves that structure and
the original observation mask.

```mermaid
flowchart LR
    A["Cell Map NxN .cdt"] --> B["Validated matrix<br/>and observation mask"]
    B --> C["Train/validation split<br/>by query profile"]
    C --> D["SVD fit on train only"]
    D --> E["VAE fit on train only"]
    E --> F["Candidate clusters"]
    C --> G["PCA baseline"]
    B --> H["Masked observed-cell test"]
    F --> I["Stability across seeds"]
    F --> J["Optional enrichment<br/>with BH correction"]
```

The same deterministic query split is used throughout. SVD loadings, feature
standardization, and VAE parameters are learned from training profiles only;
validation profiles are transformed out of sample.

## What is implemented

| Component | Evidence produced |
|---|---|
| CDT ingestion | Header validation, separate query/array metadata, finite `float32` matrix |
| Missingness audit | Preserved observation mask and observed-versus-imputed counts |
| Strict SVD holdout | Train-only loadings, transformed held-out profiles, energy and RMSE diagnostics |
| Nonlinear model | Beta-annealed VAE with train-only scaling and best validation checkpoint |
| Linear baseline | Standardized PCA fit on training queries and scored on validation queries |
| Masked reconstruction | Observed interaction cells removed before SVD fitting and scored afterward |
| Cluster robustness | Pairwise adjusted Rand index across multiple K-means seeds |
| Biological validation hook | Hypergeometric over-representation tests with Benjamini-Hochberg correction |
| Reproducibility | CLI, unit tests, saved split indices, manifests, CI, and executable notebook |

## Quick start

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

cellmap-embed demo --output data/demo/synthetic_nxn.cdt
cellmap-embed all \
  --input data/demo/synthetic_nxn.cdt \
  --output-dir outputs/demo \
  --svd-components 8 \
  --latent-dim 3 \
  --clusters 4 \
  --projection pca \
  --epochs 30
```

On Windows PowerShell, put each command on one line or replace the shell
continuations above with PowerShell backticks.

## Optional functional enrichment

Supply a JSON mapping from annotation-set names to query labels:

```json
{
  "DNA repair": ["GENE1_label", "GENE2_label"],
  "Ribosome biogenesis": ["GENE3_label", "GENE4_label"]
}
```

Then add `--gene-sets annotations.json` to `cellmap-embed all`. The result is
written to `evaluation/cluster_enrichment.tsv`; provenance remains the
responsibility of the caller and is recorded in the run manifest.

## Official Cell Map data

Download the matrix-format data from the
[Cell Map Costanzo 2016 page](https://thecellmap.org/yeast/costanzo2016/), place
`SGA_NxN_clustered.cdt` in `data/raw/`, and run:

```bash
cellmap-embed all \
  --input data/raw/SGA_NxN_clustered.cdt \
  --output-dir outputs/cellmap_nxn \
  --svd-components 50 \
  --latent-dim 9 \
  --clusters 12 \
  --epochs 50
```

Raw and derived data are ignored by Git.

## Outputs

| Stage | Main artifacts |
|---|---|
| Prepare | Profiles, observation mask, metadata, audit summary |
| SVD | Scores, loadings, fit indices, singular values, scree plot |
| VAE | Embeddings, checkpoint, train-only scaler, loss history |
| Explore | Cluster assignments and UMAP/PCA projection |
| Evaluate | Shared split, PCA baseline, masked reconstruction, stability, optional enrichment |

Run the automated checks with:

```bash
python -m unittest discover -s tests -v
```

## Interpretation limits

- Zero is used as the neutral modeling baseline for missing CDT cells, but an
  unobserved cell is not treated as a measured neutral interaction.
- Query-level holdout tests representation transfer to unseen profiles; it
  does not establish causal or cross-dataset generalization.
- Masked-entry RMSE tests reconstruction under the configured imputation and
  SVD model, not biological discovery.
- Clusters remain candidate modules until enrichment and known-complex
  controls are run against a documented annotation source.

See [the methodology](docs/methodology.md) for the full analysis contract and
[the validation record](docs/validation.md) for completed and outstanding
checks.

## Primary sources

- Costanzo M. et al. “A global genetic interaction network maps a wiring
  diagram of cellular function.” *Science* (2016).
  [PubMed](https://pubmed.ncbi.nlm.nih.gov/27708008/)
- [The Cell Map: Costanzo 2016 dataset](https://thecellmap.org/yeast/costanzo2016/)

## Repository layout

```text
.
├── assets/                   # README figures generated from synthetic data
├── data/raw/                 # official data goes here; ignored by Git
├── docs/                     # methodology and validation record
├── notebooks/                # executable tutorial
├── src/cellmap_embedding/    # reusable pipeline package
└── tests/                    # deterministic end-to-end checks
```

## License

MIT
