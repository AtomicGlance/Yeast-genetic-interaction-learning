"""Exploratory clustering and two-dimensional projection."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def cluster_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_dir: str | Path,
    n_clusters: int = 12,
    seed: int = 42,
    projection: str = "umap",
) -> dict[str, object]:
    """Cluster posterior means and create an exploratory 2D view."""

    values = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels, dtype=str)
    if values.ndim != 2 or values.shape[0] != labels.shape[0]:
        raise ValueError("embeddings must be 2D and labels must match its rows.")
    if not np.isfinite(values).all():
        raise ValueError("embeddings contain non-finite values.")

    clusters = min(int(n_clusters), values.shape[0] - 1)
    if clusters < 2:
        raise ValueError("At least two clusters and three profiles are required.")
    model = KMeans(n_clusters=clusters, random_state=seed, n_init=20)
    assignments = model.fit_predict(values)

    if projection not in {"umap", "pca"}:
        raise ValueError("projection must be either 'umap' or 'pca'.")
    projection_method = "UMAP"
    if projection == "umap":
        try:
            from umap import UMAP

            coordinates = UMAP(
                n_components=2,
                n_neighbors=min(15, values.shape[0] - 1),
                min_dist=0.2,
                metric="euclidean",
                random_state=seed,
            ).fit_transform(values)
        except Exception:
            projection_method = "PCA fallback"
            coordinates = PCA(n_components=2, random_state=seed).fit_transform(values)
    else:
        projection_method = "PCA"
        coordinates = PCA(n_components=2, random_state=seed).fit_transform(values)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "label": labels,
            "cluster": assignments,
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
        }
    )
    frame.to_csv(destination / "cluster_assignments.tsv", sep="\t", index=False)

    figure, axis = plt.subplots(figsize=(8, 6))
    palette = ("#386cb0", "#d9a441", "#e67e22", "#788c3a", "#c45a84")
    markers = ("o", "s", "^", "D", "P", "X", "v", "<", ">")
    for cluster_id in range(clusters):
        member_mask = assignments == cluster_id
        axis.scatter(
            coordinates[member_mask, 0],
            coordinates[member_mask, 1],
            color=palette[cluster_id % len(palette)],
            marker=markers[(cluster_id // len(palette)) % len(markers)],
            label=str(cluster_id),
            s=30,
            alpha=0.82,
            linewidths=0,
        )
    axis.set(
        title=f"Exploratory latent-space clusters ({projection_method})",
        xlabel=f"{projection_method} 1",
        ylabel=f"{projection_method} 2",
    )
    legend = axis.legend(
        title="Cluster",
        loc="best",
        fontsize=8,
        ncol=2 if clusters > 6 else 1,
    )
    axis.add_artist(legend)
    axis.grid(alpha=0.18)
    figure.tight_layout()
    figure.savefig(destination / "latent_clusters.png", dpi=180)
    plt.close(figure)

    summary: dict[str, object] = {
        "profiles": int(values.shape[0]),
        "latent_dimensions": int(values.shape[1]),
        "clusters": clusters,
        "inertia": float(model.inertia_),
        "projection_method": projection_method,
        "random_seed": seed,
        "interpretation": "exploratory candidate modules; functional validation required",
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {
        "assignments": assignments,
        "projection": coordinates,
        "summary": summary,
    }
