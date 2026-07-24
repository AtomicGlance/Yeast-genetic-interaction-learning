from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from cellmap_embedding.cdt import load_prepared, read_cdt, save_prepared
from cellmap_embedding.clustering import cluster_embeddings
from cellmap_embedding.decomposition import run_svd
from cellmap_embedding.demo import generate_synthetic_cdt
from cellmap_embedding.evaluation import (
    cluster_stability,
    enrich_clusters,
    linear_pca_baseline,
    make_query_split,
    masked_svd_benchmark,
)
from cellmap_embedding.vae import train_vae


class PipelineTest(unittest.TestCase):
    def test_end_to_end_synthetic_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = generate_synthetic_cdt(
                root / "synthetic.cdt",
                n_queries=24,
                n_arrays=30,
                n_modules=3,
                missing_rate=0.12,
                seed=7,
            )
            profiles = read_cdt(source)
            self.assertEqual(profiles.shape, (24, 30))
            self.assertTrue(np.isfinite(profiles.matrix).all())
            self.assertGreater(profiles.observed_fraction, 0.7)
            self.assertLess(profiles.observed_fraction, 1.0)
            self.assertTrue(np.all(profiles.matrix[~profiles.observed_mask] == 0))

            archive = save_prepared(profiles, root / "prepared")
            reloaded = load_prepared(archive)
            np.testing.assert_allclose(reloaded.matrix, profiles.matrix)
            np.testing.assert_array_equal(reloaded.observed_mask, profiles.observed_mask)

            training_indices, validation_indices = make_query_split(
                reloaded.shape[0], validation_fraction=0.2, seed=11
            )
            self.assertEqual(len(training_indices), 19)
            self.assertEqual(len(validation_indices), 5)
            self.assertEqual(
                len(np.intersect1d(training_indices, validation_indices)), 0
            )

            svd_result = run_svd(
                reloaded,
                root / "svd",
                n_components=6,
                seed=11,
                fit_query_indices=training_indices,
            )
            scores = np.asarray(svd_result["query_scores"])
            self.assertEqual(scores.shape, (24, 6))
            self.assertTrue(np.isfinite(scores).all())
            self.assertGreater(svd_result["summary"]["captured_energy_fraction"], 0)
            self.assertEqual(svd_result["summary"]["fit_query_profiles"], 19)
            self.assertEqual(svd_result["summary"]["out_of_sample_query_profiles"], 5)

            baseline = linear_pca_baseline(
                scores,
                training_indices,
                validation_indices,
                latent_dim=2,
            )
            self.assertTrue(np.isfinite(baseline["validation_rmse"]))

            masked = masked_svd_benchmark(
                reloaded,
                training_indices,
                n_components=6,
                holdout_fraction=0.05,
                seed=11,
            )
            self.assertGreater(masked["held_out_cells"], 0)
            self.assertTrue(np.isfinite(masked["masked_rmse"]))
            self.assertTrue(np.isfinite(masked["zero_baseline_rmse"]))

            vae_result = train_vae(
                scores,
                reloaded.row_label,
                root / "vae",
                latent_dim=2,
                epochs=4,
                batch_size=8,
                warmup_epochs=3,
                patience=4,
                seed=11,
                training_indices=training_indices,
                validation_indices=validation_indices,
            )
            embeddings = np.asarray(vae_result["embeddings"])
            self.assertEqual(embeddings.shape, (24, 2))
            self.assertTrue(np.isfinite(embeddings).all())
            self.assertEqual(vae_result["summary"]["training_profiles"], 19)
            self.assertEqual(vae_result["summary"]["validation_profiles"], 5)
            self.assertTrue(
                np.isfinite(vae_result["summary"]["best_validation_reconstruction"])
            )

            cluster_result = cluster_embeddings(
                embeddings,
                reloaded.row_label,
                root / "clusters",
                n_clusters=3,
                seed=11,
                projection="pca",
            )
            assignments = np.asarray(cluster_result["assignments"])
            self.assertEqual(assignments.shape, (24,))
            self.assertEqual(len(np.unique(assignments)), 3)

            stability = cluster_stability(
                embeddings, n_clusters=3, seeds=(3, 5, 7)
            )
            self.assertGreaterEqual(stability["minimum_adjusted_rand_index"], -1.0)
            self.assertLessEqual(stability["mean_adjusted_rand_index"], 1.0)

            labels = reloaded.row_label
            gene_sets = {
                "first_cluster_members": labels[assignments == assignments[0]].tolist(),
                "small_control": labels[-3:].tolist(),
            }
            enrichment = enrich_clusters(assignments, labels, gene_sets)
            self.assertEqual(len(enrichment), len(np.unique(assignments)) * 2)
            self.assertTrue(enrichment["q_value"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
