"""Generate deterministic synthetic CDT data for tutorials and tests."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def generate_synthetic_cdt(
    output_path: str | Path,
    n_queries: int = 48,
    n_arrays: int = 64,
    n_modules: int = 4,
    missing_rate: float = 0.08,
    seed: int = 42,
) -> Path:
    """Write a small structured matrix that mimics the Cell Map CDT layout."""

    if min(n_queries, n_arrays, n_modules) < 2:
        raise ValueError("Synthetic dimensions and module count must be at least two.")
    if not 0 <= missing_rate < 1:
        raise ValueError("missing_rate must be in [0, 1).")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    query_modules = np.arange(n_queries) % n_modules
    array_modules = np.arange(n_arrays) % n_modules
    module_effects = np.full((n_modules, n_modules), 0.06, dtype=np.float32)
    np.fill_diagonal(module_effects, -0.42)
    for module in range(n_modules):
        module_effects[module, (module + 1) % n_modules] = 0.24

    low_rank_query = rng.normal(size=(n_queries, 3))
    low_rank_array = rng.normal(size=(n_arrays, 3))
    matrix = module_effects[query_modules[:, None], array_modules[None, :]]
    matrix = matrix + 0.07 * (low_rank_query @ low_rank_array.T)
    matrix = matrix + rng.normal(0, 0.035, size=matrix.shape)
    matrix = matrix.astype(np.float32)
    missing = rng.random(matrix.shape) < missing_rate

    query_strains = [f"synQ{i + 1:04d}" for i in range(n_queries)]
    query_orfs = [f"YQ{i + 1:04d}W" for i in range(n_queries)]
    query_names = [f"QGENE{i + 1:03d}" for i in range(n_queries)]
    query_labels = [name.lower() for name in query_names]

    array_strains = [f"synA{i + 1:04d}" for i in range(n_arrays)]
    array_orfs = [f"YA{i + 1:04d}C" for i in range(n_arrays)]
    array_names = [f"AGENE{i + 1:03d}" for i in range(n_arrays)]
    array_labels = [name.lower() for name in array_names]

    blank_metadata = [""] * 5
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["GID", "Strain", "ORF", "Name", "Label", "GWEIGHT", *array_strains])
        writer.writerow(["AID", *blank_metadata, *[f"ARRY{i + 1:04d}X" for i in range(n_arrays)]])
        writer.writerow(["ORF", *blank_metadata, *array_orfs])
        writer.writerow(["Name", *blank_metadata, *array_names])
        writer.writerow(["Label", *blank_metadata, *array_labels])
        writer.writerow(["EWEIGHT", *blank_metadata, *["1"] * n_arrays])

        for row_index in range(n_queries):
            values = [
                "" if missing[row_index, col_index] else f"{matrix[row_index, col_index]:.5f}"
                for col_index in range(n_arrays)
            ]
            writer.writerow(
                [
                    f"GENE{row_index + 1:04d}X",
                    query_strains[row_index],
                    query_orfs[row_index],
                    query_names[row_index],
                    query_labels[row_index],
                    "1",
                    *values,
                ]
            )
    return destination

