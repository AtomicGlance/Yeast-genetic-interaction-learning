"""Linear representation learning and diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd

from .cdt import PreparedProfiles


def run_svd(
    profiles: PreparedProfiles,
    output_dir: str | Path,
    n_components: int = 50,
    seed: int = 42,
    fit_query_indices: np.ndarray | None = None,
) -> dict[str, object]:
    """Fit randomized SVD on selected queries and transform every profile."""

    matrix = profiles.matrix.astype(np.float32, copy=False)
    if fit_query_indices is None:
        fit_indices = np.arange(matrix.shape[0], dtype=int)
    else:
        fit_indices = np.asarray(fit_query_indices, dtype=int)
        if fit_indices.ndim != 1 or len(np.unique(fit_indices)) != len(fit_indices):
            raise ValueError("fit_query_indices must be a unique one-dimensional array.")
        if len(fit_indices) < 2 or fit_indices.min() < 0 or fit_indices.max() >= len(matrix):
            raise ValueError("fit_query_indices are empty, too small, or out of range.")
    fit_matrix = matrix[fit_indices]
    maximum = min(fit_matrix.shape)
    if maximum < 2:
        raise ValueError("SVD requires at least a 2 x 2 matrix.")
    components = min(int(n_components), maximum - 1)
    if components < 1:
        raise ValueError("n_components must be positive.")

    _, singular_values, vt_matrix = randomized_svd(
        fit_matrix,
        n_components=components,
        n_iter=7,
        random_state=seed,
        flip_sign=True,
    )
    query_scores = matrix @ vt_matrix.T
    squared_energy = singular_values**2
    total_energy = float(np.square(fit_matrix, dtype=np.float64).sum())
    energy_fraction = squared_energy / total_energy if total_energy else np.zeros_like(squared_energy)
    cumulative_energy = np.cumsum(energy_fraction)

    reconstruction = query_scores @ vt_matrix
    residual = matrix - reconstruction
    rmse_all = float(np.sqrt(np.mean(np.square(residual, dtype=np.float64))))
    if profiles.observed_mask.any():
        rmse_observed = float(
            np.sqrt(
                np.mean(
                    np.square(
                        residual[profiles.observed_mask],
                        dtype=np.float64,
                    )
                )
            )
        )
    else:
        rmse_observed = float("nan")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "svd.npz",
        query_scores=query_scores.astype(np.float32),
        singular_values=singular_values.astype(np.float32),
        array_loadings=vt_matrix.astype(np.float32),
        energy_fraction=energy_fraction.astype(np.float32),
        fit_query_indices=fit_indices,
    )

    component_names = [f"svd_{index + 1:02d}" for index in range(components)]
    query_frame = pd.DataFrame(query_scores, columns=component_names)
    query_frame.insert(0, "label", profiles.row_label)
    query_frame.insert(0, "name", profiles.row_name)
    query_frame.insert(0, "orf", profiles.row_orf)
    query_frame.insert(0, "strain", profiles.row_strain)
    query_frame.to_csv(destination / "query_scores.tsv", sep="\t", index=False)

    loading_frame = pd.DataFrame(vt_matrix.T, columns=component_names)
    loading_frame.insert(0, "label", profiles.col_label)
    loading_frame.insert(0, "name", profiles.col_name)
    loading_frame.insert(0, "orf", profiles.col_orf)
    loading_frame.insert(0, "strain", profiles.col_strain)
    loading_frame.to_csv(destination / "array_loadings.tsv", sep="\t", index=False)

    singular_frame = pd.DataFrame(
        {
            "component": np.arange(1, components + 1),
            "singular_value": singular_values,
            "energy_fraction": energy_fraction,
            "cumulative_energy_fraction": cumulative_energy,
        }
    )
    singular_frame.to_csv(destination / "singular_values.csv", index=False)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        singular_frame["component"],
        singular_frame["singular_value"],
        marker="o",
        linewidth=1.8,
        color="#386cb0",
    )
    axis.set(
        title="Randomized SVD singular values",
        xlabel="Component",
        ylabel="Singular value",
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "scree_plot.png", dpi=180)
    plt.close(figure)

    summary: dict[str, object] = {
        "query_profiles": int(profiles.shape[0]),
        "array_features": int(profiles.shape[1]),
        "components": components,
        "random_seed": seed,
        "fit_query_profiles": int(len(fit_indices)),
        "out_of_sample_query_profiles": int(matrix.shape[0] - len(fit_indices)),
        "energy_reference": "SVD fit query profiles",
        "captured_energy_fraction": float(cumulative_energy[-1]),
        "rmse_all_cells": rmse_all,
        "rmse_observed_cells": rmse_observed,
        "centered": False,
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {
        "query_scores": query_scores,
        "singular_values": singular_values,
        "array_loadings": vt_matrix,
        "summary": summary,
    }

