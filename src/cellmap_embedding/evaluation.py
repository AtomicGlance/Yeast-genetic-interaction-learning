"""Out-of-sample and biological evaluation helpers."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd

from .cdt import PreparedProfiles


def make_query_split(
    n_profiles: int,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic, disjoint train/validation split by query profile."""

    if n_profiles < 8:
        raise ValueError("At least eight query profiles are required.")
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between zero and 0.5.")
    validation_size = max(1, int(round(n_profiles * validation_fraction)))
    indices = np.random.default_rng(seed).permutation(n_profiles)
    return np.sort(indices[validation_size:]), np.sort(indices[:validation_size])


def linear_pca_baseline(
    features: np.ndarray,
    training_indices: np.ndarray,
    validation_indices: np.ndarray,
    latent_dim: int,
) -> dict[str, float | int | str]:
    """Fit a standardized PCA baseline on training profiles and score validation."""

    values = np.asarray(features, dtype=np.float32)
    training = np.asarray(training_indices, dtype=int)
    validation = np.asarray(validation_indices, dtype=int)
    if values.ndim != 2:
        raise ValueError("features must be a two-dimensional matrix.")
    components = min(int(latent_dim), values.shape[1], len(training) - 1)
    if components < 1:
        raise ValueError("The PCA baseline requires at least one component.")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(values[training])
    validation_scaled = scaler.transform(values[validation])
    model = PCA(n_components=components, svd_solver="full")
    model.fit(train_scaled)
    validation_reconstruction = model.inverse_transform(model.transform(validation_scaled))
    residual = validation_scaled - validation_reconstruction
    return {
        "model": "standardized PCA",
        "components": components,
        "training_profiles": int(len(training)),
        "validation_profiles": int(len(validation)),
        "validation_rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "validation_sse_per_profile": float(
            np.square(residual, dtype=np.float64).sum() / len(validation)
        ),
        "explained_variance_ratio": float(model.explained_variance_ratio_.sum()),
    }


def masked_svd_benchmark(
    profiles: PreparedProfiles,
    fit_query_indices: np.ndarray,
    n_components: int,
    holdout_fraction: float = 0.05,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Measure SVD reconstruction on observed cells hidden before model fitting."""

    if not 0 < holdout_fraction < 0.5:
        raise ValueError("holdout_fraction must be between zero and 0.5.")
    fit_indices = np.asarray(fit_query_indices, dtype=int)
    matrix = profiles.matrix[fit_indices].astype(np.float32, copy=True)
    observed = profiles.observed_mask[fit_indices]
    candidates = np.argwhere(observed)
    if len(candidates) < 2:
        raise ValueError("At least two observed training cells are required.")

    holdout_count = max(1, int(round(len(candidates) * holdout_fraction)))
    selected = np.random.default_rng(seed).choice(
        len(candidates), size=holdout_count, replace=False
    )
    held_out_cells = candidates[selected]
    truth = matrix[held_out_cells[:, 0], held_out_cells[:, 1]].copy()
    matrix[held_out_cells[:, 0], held_out_cells[:, 1]] = 0.0

    components = min(int(n_components), min(matrix.shape) - 1)
    if components < 1:
        raise ValueError("The masked benchmark requires at least one SVD component.")
    u_matrix, singular_values, vt_matrix = randomized_svd(
        matrix,
        n_components=components,
        n_iter=7,
        random_state=seed,
        flip_sign=True,
    )
    reconstruction = (u_matrix * singular_values) @ vt_matrix
    predictions = reconstruction[held_out_cells[:, 0], held_out_cells[:, 1]]
    return {
        "benchmark": "masked observed-cell reconstruction",
        "components": components,
        "training_profiles": int(len(fit_indices)),
        "held_out_cells": int(holdout_count),
        "held_out_fraction_of_observed_training_cells": float(
            holdout_count / len(candidates)
        ),
        "masked_rmse": float(np.sqrt(np.mean(np.square(truth - predictions)))),
        "zero_baseline_rmse": float(np.sqrt(np.mean(np.square(truth)))),
        "random_seed": seed,
    }


def cluster_stability(
    embeddings: np.ndarray,
    n_clusters: int,
    seeds: Sequence[int] = (11, 23, 37, 53),
) -> dict[str, float | int | list[int] | str]:
    """Quantify K-means agreement across seeds with adjusted Rand index."""

    values = np.asarray(embeddings, dtype=np.float32)
    clusters = min(int(n_clusters), len(values) - 1)
    if clusters < 2 or len(seeds) < 2:
        raise ValueError("Stability requires two clusters and at least two seeds.")
    assignments = [
        KMeans(n_clusters=clusters, random_state=seed, n_init=20).fit_predict(values)
        for seed in seeds
    ]
    scores = [
        adjusted_rand_score(assignments[left], assignments[right])
        for left, right in combinations(range(len(assignments)), 2)
    ]
    return {
        "metric": "pairwise adjusted Rand index",
        "clusters": clusters,
        "seeds": list(seeds),
        "comparisons": len(scores),
        "mean_adjusted_rand_index": float(np.mean(scores)),
        "minimum_adjusted_rand_index": float(np.min(scores)),
    }


def enrich_clusters(
    assignments: np.ndarray,
    labels: np.ndarray,
    gene_sets: Mapping[str, Iterable[str]],
) -> pd.DataFrame:
    """Run one-sided hypergeometric over-representation tests with BH correction."""

    cluster_ids = np.asarray(assignments)
    gene_labels = np.asarray(labels, dtype=str)
    if cluster_ids.ndim != 1 or len(cluster_ids) != len(gene_labels):
        raise ValueError("assignments and labels must be aligned one-dimensional arrays.")
    if len(set(gene_labels.tolist())) != len(gene_labels):
        raise ValueError("labels must be unique for enrichment.")

    universe = set(gene_labels.tolist())
    normalized_sets = {
        name: universe.intersection(map(str, members))
        for name, members in gene_sets.items()
    }
    rows: list[dict[str, float | int | str]] = []
    population_size = len(universe)
    for cluster_id in sorted(np.unique(cluster_ids).tolist()):
        members = set(gene_labels[cluster_ids == cluster_id].tolist())
        for name, annotation in normalized_sets.items():
            overlap = len(members & annotation)
            p_value = float(
                hypergeom.sf(
                    overlap - 1,
                    population_size,
                    len(annotation),
                    len(members),
                )
            )
            rows.append(
                {
                    "cluster": int(cluster_id),
                    "gene_set": str(name),
                    "overlap": overlap,
                    "cluster_size": len(members),
                    "set_size": len(annotation),
                    "p_value": p_value,
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "cluster",
                "gene_set",
                "overlap",
                "cluster_size",
                "set_size",
                "p_value",
                "q_value",
            ]
        )
    order = np.argsort(frame["p_value"].to_numpy())
    ranked = frame["p_value"].to_numpy()[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q_values = np.empty_like(adjusted)
    q_values[order] = np.clip(adjusted, 0.0, 1.0)
    frame["q_value"] = q_values
    return frame.sort_values(["q_value", "p_value", "cluster", "gene_set"]).reset_index(
        drop=True
    )
