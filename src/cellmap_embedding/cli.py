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
    svd_result = run_svd(
        profiles,
        root / "svd",
        n_components=args.svd_components,
        seed=args.seed,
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
    )
    cluster_result = cluster_embeddings(
        np.asarray(vae_result["embeddings"]),
        profiles.row_label,
        root / "clusters",
        n_clusters=args.clusters,
        seed=args.seed,
        projection=args.projection,
    )
    manifest = {
        "prepared_archive": str(archive),
        "shape": list(profiles.shape),
        "svd": svd_result["summary"],
        "vae": vae_result["summary"],
        "clusters": cluster_result["summary"],
    }
    (root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
