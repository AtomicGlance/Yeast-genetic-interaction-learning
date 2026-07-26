# Official Cell Map analysis

## TL;DR

The complete official Cell Map NxN matrix was processed successfully with a
strict query-profile holdout. Fifty train-fit SVD components improved
reconstruction of 507,663 masked observed cells by 9.66% relative to predicting
the neutral zero baseline. The 12-cluster latent partition was only moderately
stable across seeds, with mean adjusted Rand index 0.589 and minimum 0.430.

These results validate the pipeline on real data, but they do not establish
biological modules. Cluster sizes ranged from 9 to 680 profiles, and no
external pathway annotation was supplied.

## Context and methods

### Source

- Dataset: Cell Map Costanzo 2016 `SGA_NxN_clustered.cdt`
- Source page: https://thecellmap.org/yeast/costanzo2016/
- Downloaded file SHA-256:
  `10e82acc42fe66416111cfecd7b62040c284664741df15bd2c3d95f7f410bd9c`
- Analysis date: 2026-07-26

The 84.6 MB source matrix is not committed. The checksum fixes the exact input
used for the registered result.

### Configuration

```text
query split              80% train / 20% validation
SVD components           50
VAE latent dimensions    9
VAE epochs               50 maximum, patience 12
VAE warmup               25 epochs
batch size               128
candidate clusters       12
projection               PCA
masked-cell fraction     5%
random seed              42
cluster-stability seeds  11, 23, 37, 53
```

Environment: Python 3.13.6, NumPy 2.2.6, pandas 2.3.1,
scikit-learn 1.7.1, and PyTorch 2.9.1 CPU.

### Exact command

```bash
cellmap-embed all \
  --input data/raw/SGA_NxN_clustered.cdt \
  --output-dir outputs/official_cellmap_full \
  --svd-components 50 \
  --latent-dim 9 \
  --clusters 12 \
  --projection pca \
  --epochs 50 \
  --batch-size 128 \
  --warmup-epochs 25 \
  --validation-fraction 0.2 \
  --masked-fraction 0.05 \
  --seed 42
```

## Data audit

| Check | Result |
|---|---:|
| Query profiles | 3,608 |
| Array features | 3,892 |
| Matrix cells | 14,042,336 |
| Observed cells | 12,698,939 |
| Observed fraction | 90.43% |
| Missing cells retained in the mask | 1,343,397 |
| Observed epsilon range | -1.162 to 0.877 |
| Observed epsilon mean | -0.00391 |

Missing cells were represented by zero only after the observation mask was
saved. The masked reconstruction benchmark sampled only originally observed
training cells.

## Results

| Evaluation | Result | Interpretation |
|---|---:|---|
| Training query profiles | 2,886 | Used to fit SVD loadings and VAE scaling |
| Held-out query profiles | 722 | Never used to fit the SVD loadings |
| SVD energy captured | 26.60% | Fifty components retain a minority of total squared signal |
| SVD RMSE on observed cells | 0.03831 | Reconstruction across all observed cells |
| Masked-cell RMSE | 0.04044 | Performance on 507,663 cells hidden before fitting |
| Zero-baseline RMSE | 0.04476 | Predicting the neutral zero score |
| Relative masked-RMSE improvement | 9.66% | Positive but modest reconstruction gain |
| Best VAE validation reconstruction loss | 30.4943 | Best held-out query-profile checkpoint |
| VAE epochs completed | 21 of 50 | Early stopping activated |
| Mean pairwise cluster ARI | 0.589 | Moderate agreement across seeds |
| Minimum pairwise cluster ARI | 0.430 | Material seed sensitivity |
| Cluster-size range | 9–680 | Highly uneven candidate partition |

![Official-data SVD scree plot](../assets/official_cellmap_scree.png)

![Official-data VAE loss](../assets/official_cellmap_vae_loss.png)

![Official-data latent clusters](../assets/official_cellmap_clusters.png)

## Takeaways

1. The pipeline handles the full official matrix without losing the original
   observation mask or leaking held-out query profiles into SVD fitting.
2. Low-rank reconstruction is better than the neutral-zero baseline, but the
   9.66% RMSE improvement is not large enough to treat reconstruction quality
   as settled.
3. The 12-cluster solution is exploratory. Moderate ARI and the 9–680 profile
   size range show that the partition is sensitive and imbalanced.
4. No pathway or Gene Ontology enrichment was run. Cluster identities therefore
   remain unvalidated candidate modules.

## Reproducibility boundary

The repository versions the compact summary, cluster-size table, figures,
method, source URL, and source checksum. It intentionally excludes the source
matrix, trained model, full embeddings, and other large derived artifacts.
Anyone reproducing the run must download the source from Cell Map and verify
its SHA-256 before running the command above.
