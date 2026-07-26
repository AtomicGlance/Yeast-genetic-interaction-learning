"""Build the executed-summary notebook for the registered Cell Map run."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "02_official_cellmap_results.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


notebook = nbf.v4.new_notebook()
notebook["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
notebook["metadata"]["language_info"] = {"name": "python", "version": "3.13"}
notebook["cells"] = [
    markdown(
        """
        # Official Cell Map analysis

        ## tl;dr

        The complete 3,608 × 3,892 Cell Map matrix was processed with a strict
        query-profile holdout. The 50-component SVD improved masked-cell RMSE
        by 9.66% over a neutral-zero baseline. The 12-cluster partition was
        only moderately stable across seeds (mean ARI 0.589; minimum 0.430),
        so the clusters remain exploratory rather than validated biological
        modules.
        """
    ),
    markdown(
        """
        ## Context & Methods

        This notebook reads the compact, versioned result files produced by the
        registered full-data run. The raw Cell Map matrix and large model
        artifacts are intentionally excluded from Git. The exact source URL,
        SHA-256 checksum, configuration, and rerun command are preserved in
        `docs/official_data_analysis.md`.

        ### Key Assumptions

        - Query profiles are the independent split unit.
        - Missing matrix cells are zero-filled only after preserving the
          observation mask.
        - The masked-cell benchmark samples originally observed training cells.
        - Cluster stability is descriptive and is not biological validation.
        """
    ),
    code(
        """
        from pathlib import Path
        import json

        import matplotlib.pyplot as plt
        import pandas as pd

        ROOT = Path.cwd()
        if ROOT.name == "notebooks":
            ROOT = ROOT.parent

        RESULT_DIR = ROOT / "results" / "official_cellmap_2016"
        summary = json.loads((RESULT_DIR / "summary.json").read_text(encoding="utf-8"))
        cluster_sizes = pd.read_csv(RESULT_DIR / "cluster_sizes.csv")
        print(f"Registered analysis date: {summary['analysis_date']}")
        print(f"Source SHA-256: {summary['source']['sha256']}")
        """
    ),
    markdown("## Data"),
    code(
        """
        data = summary["data"]
        pd.DataFrame(
            {
                "value": [
                    data["query_profiles"],
                    data["array_features"],
                    data["total_cells"],
                    data["observed_cells"],
                    f"{data['observed_fraction']:.2%}",
                    data["zero_imputed_missing_cells"],
                ]
            },
            index=[
                "Query profiles",
                "Array features",
                "Matrix cells",
                "Observed cells",
                "Observed fraction",
                "Missing cells retained in mask",
            ],
        )
        """
    ),
    markdown("## Results"),
    code(
        """
        results = summary["results"]
        pd.DataFrame(
            {
                "observed_result": [
                    results["training_query_profiles"],
                    results["held_out_query_profiles"],
                    f"{results['captured_energy_fraction']:.2%}",
                    f"{results['masked_cell_rmse']:.5f}",
                    f"{results['zero_baseline_rmse']:.5f}",
                    f"{results['relative_masked_rmse_improvement']:.2%}",
                    f"{results['mean_pairwise_adjusted_rand_index']:.3f}",
                    f"{results['minimum_pairwise_adjusted_rand_index']:.3f}",
                ]
            },
            index=[
                "Training query profiles",
                "Held-out query profiles",
                "SVD energy captured",
                "Masked-cell RMSE",
                "Zero-baseline RMSE",
                "Relative RMSE improvement",
                "Mean cluster ARI",
                "Minimum cluster ARI",
            ],
        )
        """
    ),
    code(
        """
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.bar(
            cluster_sizes["cluster"].astype(str),
            cluster_sizes["profiles"],
            color="#386cb0",
        )
        axis.set(
            title="Official Cell Map candidate clusters are highly uneven",
            xlabel="Candidate cluster",
            ylabel="Query profiles",
        )
        axis.grid(axis="y", alpha=0.2)
        figure.tight_layout()
        plt.show()
        """
    ),
    markdown(
        """
        ## Takeaways

        1. The full official matrix executes through the strict holdout and
           evaluation path.
        2. Masked-cell reconstruction beats the neutral-zero baseline, but the
           improvement is modest.
        3. Seed sensitivity and the 9–680 profile cluster-size range prevent a
           strong claim that the 12 clusters are stable biological modules.
        4. External Gene Ontology or pathway annotations are still required
           before assigning biological meaning.
        """
    ),
    code(
        """
        assert summary["source"]["sha256"] == (
            "10e82acc42fe66416111cfecd7b62040c284664741df15bd2c3d95f7f410bd9c"
        )
        assert results["training_query_profiles"] + results["held_out_query_profiles"] == 3608
        assert results["masked_cell_rmse"] < results["zero_baseline_rmse"]
        assert cluster_sizes["profiles"].sum() == 3608
        assert cluster_sizes["profiles"].min() == results["minimum_cluster_size"]
        assert cluster_sizes["profiles"].max() == results["maximum_cluster_size"]
        print("All registered-result checks passed.")
        """
    ),
]

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, NOTEBOOK_PATH)
print(NOTEBOOK_PATH)
