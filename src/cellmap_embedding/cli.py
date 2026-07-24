"""Command-line entry point for the Cell Map representation-learning pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cdt import load_prepared, read_cdt, save_prepared
from .clustering import cluster_embeddings
from .decomposition import run_svd
from .demo import generate_synthetic_cdt
from .evaluation import (
    cluster_stability,
    enrich_clusters,
    linear_pca_baseline,
    make_query_split,
    masked_svd_benchmark,
)
from .vae import train_vae


def _prepare(input_path: str, output_dir: Path):
    profiles = read_cdt(input_path)
    archive = save_prepared(profiles, output_dir)
    return profiles, archive


def _load_svd(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        return archive["query_scores"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cellmap-embed",
        description="Learn compact representations of Cell Map genetic-interaction profiles.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Generate a deterministic synthetic CDT.")
    demo.add_argument("--output", required=True)
    demo.add_argument("--queries", type=int, default=48)
    demo.add_argument("--arrays", type=int, default=64)
    demo.add_argument("--modules", type=int, default=4)
    demo.add_argument("--missing-rate", type=float, default=0.08)
    demo.add_argument("--seed", type=int, default=42)

    prepare = subparsers.add_parser("prepare", help="Parse and audit a CDT file.")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output-dir", required=True)

    svd = subparsers.add_parser("svd", help="Run randomized SVD.")
    svd.add_argument("--prepared", required=True)
    svd.add_argument("--output-dir", required=True)
    svd.add_argument("--components", type=int, default=50)
    svd.add_argument("--seed", type=int, default=42)

    vae = subparsers.add_parser("vae", help="Train a VAE on SVD query scores.")
    vae.add_argument("--svd", required=True)
    vae.add_argument("--prepared", required=True)
    vae.add_argument("--output-dir", required=True)
    vae.add_argument("--latent-dim", type=int, default=9)
    vae.add_argument("--epochs", type=int, default=50)
    vae.add_argument("--batch-size", type=int, default=128)
    vae.add_argument("--warmup-epochs", type=int, default=25)
    vae.add_argument("--seed", type=int, default=42)

    cluster = subparsers.add_parser("cluster", help="Cluster VAE posterior means.")
    cluster.add_argument("--embeddings", required=True)
    cluster.add_argument("--output-dir", required=True)
    cluster.add_argument("--clusters", type=int, default=12)
    cluster.add_argument("--projection", choices=("umap", "pca"), default="umap")
    cluster.add_argument("--seed", type=int, default=42)

    all_steps = subparsers.add_parser("all", help="Run prepare, SVD, VAE, and clustering.")
    all_steps.add_argument("--input", required=True)
    all_steps.add_argument("--output-dir", required=True)
    all_steps.add_argument("--svd-components", type=int, default=50)
    all_steps.add_argument("--latent-dim", type=int, default=9)
    all_steps.add_argument("--clusters", type=int, default=12)
    all_steps.add_argument("--projection", choices=("umap", "pca"), default="umap")
    all_steps.add_argument("--epochs", type=int, default=50)
    all_steps.add_argument("--batch-size", type=int, default=128)
    all_steps.add_argument("--warmup-epochs", type=int, default=25)
    all_steps.add_argument("--validation-fraction", type=float, default=0.2)
    all_steps.add_argument("--masked-fraction", type=float, default=0.05)
    all_steps.add_argument(
        "--gene-sets",
        help="Optional JSON mapping of annotation-set names to query labels.",
    )
    all_steps.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "demo":
        path = generate_synthetic_cdt(
            args.output,
            n_queries=args.queries,
            n_arrays=args.arrays,
            n_modules=args.modules,
            missing_rate=args.missing_rate,
            seed=args.seed,
        )
        print(path)
        return 0

    if args.command == "prepare":
        profiles, archive = _prepare(args.input, Path(args.output_dir))
        print(json.dumps({"archive": str(archive), "shape": profiles.shape}))
        return 0

    if args.command == "svd":
        profiles = load_prepared(args.prepared)
        result = run_svd(profiles, args.output_dir, args.components, args.seed)
        print(json.dumps(result["summary"]))
        return 0

    if args.command == "vae":
        profiles = load_prepared(args.prepared)
        scores = _load_svd(Path(args.svd))
        result = train_vae(
            scores,
            profiles.row_label,
            args.output_dir,
            latent_dim=args.latent_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            warmup_epochs=args.warmup_epochs,
            seed=args.seed,
        )
        print(json.dumps(result["summary"]))
        return 0

    if args.command == "cluster":
        frame_path = Path(args.embeddings)
        import pandas as pd

        frame = pd.read_csv(frame_path, sep="\t")
        latent_columns = [column for column in frame.columns if column.startswith("z_")]
        result = cluster_embeddings(
            frame[latent_columns].to_numpy(dtype=np.float32),
            frame["label"].to_numpy(dtype=str),
            args.output_dir,
            n_clusters=args.clusters,
            seed=args.seed,
            projection=args.projection,
        )
        print(json.dumps(result["summary"]))
        return 0

    root = Path(args.output_dir)
    profiles, archive = _prepare(args.input, root / "prepared")
    training_indices, validation_indices = make_query_split(
        profiles.shape[0],
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    evaluation_dir = root / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        evaluation_dir / "query_split.npz",
        training_indices=training_indices,
        validation_indices=validation_indices,
    )
    svd_result = run_svd(
        profiles,
        root / "svd",
        n_components=args.svd_components,
        seed=args.seed,
        fit_query_indices=training_indices,
    )
    vae_result = train_vae(
        np.asarray(svd_result["query_scores"]),
        profiles.row_label,
        root / "vae",
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        warmup_epochs=args.warmup_epochs,
        seed=args.seed,
        training_indices=training_indices,
        validation_indices=validation_indices,
    )
    cluster_result = cluster_embeddings(
        np.asarray(vae_result["embeddings"]),
        profiles.row_label,
        root / "clusters",
        n_clusters=args.clusters,
        seed=args.seed,
        projection=args.projection,
    )
    evaluation = {
        "query_split": {
            "unit": "query profiles",
            "training_profiles": int(len(training_indices)),
            "validation_profiles": int(len(validation_indices)),
            "validation_fraction": args.validation_fraction,
            "random_seed": args.seed,
        },
        "linear_baseline": linear_pca_baseline(
            np.asarray(svd_result["query_scores"]),
            training_indices,
            validation_indices,
            latent_dim=args.latent_dim,
        ),
        "masked_reconstruction": masked_svd_benchmark(
            profiles,
            training_indices,
            n_components=args.svd_components,
            holdout_fraction=args.masked_fraction,
            seed=args.seed,
        ),
        "cluster_stability": cluster_stability(
            np.asarray(vae_result["embeddings"]),
            n_clusters=args.clusters,
        ),
    }
    if args.gene_sets:
        with Path(args.gene_sets).open("r", encoding="utf-8") as handle:
            gene_sets = json.load(handle)
        enrichment = enrich_clusters(
            np.asarray(cluster_result["assignments"]),
            profiles.row_label,
            gene_sets,
        )
        enrichment.to_csv(
            evaluation_dir / "cluster_enrichment.tsv", sep="\t", index=False
        )
        evaluation["biological_enrichment"] = {
            "status": "completed",
            "annotation_source": str(Path(args.gene_sets)),
            "tests": int(len(enrichment)),
            "significant_tests_q_0_05": int((enrichment["q_value"] <= 0.05).sum()),
        }
    else:
        evaluation["biological_enrichment"] = {
            "status": "not run",
            "reason": "No --gene-sets annotation JSON was supplied.",
        }
    (evaluation_dir / "summary.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )
    manifest = {
        "prepared_archive": str(archive),
        "shape": list(profiles.shape),
        "svd": svd_result["summary"],
        "vae": vae_result["summary"],
        "clusters": cluster_result["summary"],
        "evaluation": evaluation,
    }
    (root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
