# Learning structure in the yeast genetic-interaction map

An end-to-end **data-analysis and bioinformatics project** for turning the Cell
Map’s quantitative yeast genetic-interaction profiles into compact,
interpretable representations. It demonstrates reproducible data ingestion,
quality-aware preprocessing, randomized singular value decomposition (SVD), a
beta-annealed variational autoencoder (VAE), K-means clustering, UMAP/PCA
visualization, and validation through automated tests and an executable
notebook.

> Portfolio status: the code and tutorial are executed on deterministic
> synthetic data, and the complete pipeline is smoke-tested against the
> official `SGA_NxN_clustered.cdt` file with a reduced 20-component,
> five-epoch configuration. Biological conclusions require a full, documented
> run and downstream functional-enrichment analysis.

![Synthetic demonstration of the pipeline](assets/demo_overview.png)

## Why this project matters

The Costanzo et al. global interaction map contains measurements from roughly
23 million double mutants and covers about 90% of budding-yeast genes. This
repository shows how to:

- parse the published Clustered Data Table (`.cdt`) format safely;
- retain both epsilon values and an observation mask;
- reduce thousands of interaction-profile features with randomized SVD;
- learn a nonlinear latent representation with a reproducible VAE;
- explore candidate gene modules without overstating clusters as biological
  truth; and
- package the analysis as a tested command-line workflow and executable
  notebook.

## Data-analysis skills demonstrated

| Skill | Evidence in this repository |
|---|---|
| Data ingestion and wrangling | A reusable parser converts the published `.cdt` matrix into numerical profiles while preserving query and array metadata. |
| Data-quality handling | Missing measurements are tracked with an explicit observation mask; observed and imputed cells are reported separately. |
| Exploratory data analysis | Matrix dimensions, coverage, value ranges, reconstruction diagnostics, and cluster assignments are summarized as auditable outputs. |
| Linear dimensionality reduction | Randomized SVD provides a scalable, interpretable baseline with singular values, loadings, scores, and reconstruction error. |
| Machine learning | A reproducible beta-annealed VAE learns a nonlinear compressed representation from the SVD scores. |
| Unsupervised learning | K-means identifies exploratory candidate modules, with careful separation between statistical clusters and validated biology. |
| Data visualization | Scree, loss-history, and UMAP/PCA embedding plots communicate model behavior and latent structure. |
| Reproducibility and software engineering | Fixed random seeds, a command-line interface, unit tests, an executed notebook, saved configuration, and documented limitations make the work reviewable and rerunnable. |

Together, these components show practical ability with Python, NumPy, pandas,
scikit-learn, PyTorch, quantitative validation, scientific communication, and
reproducible analytical workflow design.

## Important data-model correction

The published NxN matrix is **rectangular**, not a fully symmetric gene-by-gene
matrix: rows are query mutant strains and columns are array mutant strains.
The official May 2016 file used for validation contains 3,608 query profiles
and 3,892 array-strain features. This pipeline preserves that structure instead
of mirroring observations into a scientifically misleading square matrix.

```mermaid
flowchart LR
    A["Cell Map NxN .cdt"] --> B["Validated profile matrix<br/>+ observation mask"]
    B --> C["Randomized SVD<br/>50 components"]
    C --> D["Beta-annealed VAE<br/>9-dimensional latent space"]
    D --> E["K-means modules"]
    D --> F["UMAP / PCA view"]
    E --> G["Functional enrichment<br/>(future validation)"]
```

## Quick start

Create an environment and install the package:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the deterministic demonstration:

```bash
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

On Windows PowerShell, either place the command on one line or replace the
backslashes above with PowerShell backticks.

## Run on the official Cell Map data

1. Visit the
   [Cell Map Costanzo 2016 download page](https://thecellmap.org/yeast/costanzo2016/).
2. Download **Raw genetic interaction datasets: Matrix format**.
3. Extract `SGA_NxN_clustered.cdt` into `data/raw/`.
4. Run:

```bash
cellmap-embed all \
  --input data/raw/SGA_NxN_clustered.cdt \
  --output-dir outputs/cellmap_nxn \
  --svd-components 50 \
  --latent-dim 9 \
  --clusters 12 \
  --epochs 50
```

Raw and derived data are ignored by Git. This keeps the repository lightweight
and ensures the dataset remains distributed from its authoritative source.

## Outputs

| Stage | Main artifacts |
|---|---|
| Prepare | compressed profiles, observation mask, row/column metadata, JSON audit summary |
| SVD | query scores, array loadings, singular values, reconstruction diagnostics, scree plot |
| VAE | latent embeddings, checkpoint, scaler, train/validation history, loss plot |
| Explore | cluster assignments, 2D embedding, labeled exploratory visualization |

The VAE consumes the 50-dimensional SVD scores by default. Its nine-dimensional
latent space is therefore a compression, unlike the six-input/nine-latent
configuration discussed in the original exploratory chat.

## Reproducibility and validation

```bash
python -m unittest discover -s tests -v
python -m jupyter nbconvert \
  --execute --to notebook --inplace notebooks/01_quickstart.ipynb
```

The test suite checks CDT parsing, missing-value masking, deterministic SVD,
VAE output shape and finiteness, and clustering. The notebook is a
reader-facing walkthrough using clearly labeled synthetic data.

## Scientific limitations

- Blank CDT cells are zero-imputed for modeling because epsilon zero is the
  neutral baseline, but missing does not necessarily mean measured neutral.
  The observation mask is always retained and reconstruction error is reported
  separately on observed cells.
- SVD and VAE axes are representations, not biological mechanisms.
- K-means groups are exploratory candidate modules. Gene Ontology or pathway
  enrichment, stability analysis, and comparison with published profile
  similarities are required before assigning function.
- A random train/validation split across query profiles tests reconstruction
  generalization to held-out profiles; it does not establish causal or
  biological generalization.

See [docs/methodology.md](docs/methodology.md) for the full analysis contract.
The [validation record](docs/validation.md) separates engineering checks from
scientific claims.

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
├── docs/                     # methodology and CV/interview notes
├── notebooks/                # executable tutorial
├── src/cellmap_embedding/    # reusable pipeline package
└── tests/                    # deterministic end-to-end checks
```
