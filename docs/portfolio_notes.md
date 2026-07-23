# CV and interview notes

## CV bullet after a full official-data run

> Built a reproducible Python/PyTorch pipeline for the Cell Map yeast genetic-
> interaction network, parsing a 3,608 × 3,892 NxN epsilon-profile matrix,
> benchmarking randomized SVD, and learning beta-annealed VAE embeddings for
> exploratory gene-module discovery; added automated tests, audit metadata,
> and an executable tutorial.

Use this bullet only after rerunning the repository on the official file and
reviewing the generated summaries.

## Short project description

I converted a large published yeast genetic-interaction dataset into a tested
representation-learning workflow. I first used SVD as a linear baseline, then
trained a VAE on the SVD scores, and explored the latent space with clustering
and two-dimensional projection. I kept missingness explicit and separated
computational clusters from biological claims that would require enrichment
validation.

## Interview talking points

- Why the official matrix is rectangular rather than symmetric.
- Why missing values and true epsilon zeros must remain distinguishable.
- Why randomized SVD is a useful scalable baseline.
- Why a 9D latent space should compress a larger feature space.
- What KL warm-up does and what it cannot guarantee.
- Why train/validation reconstruction is not the same as biological validity.
- How pathway enrichment and stability analysis would extend the project.

