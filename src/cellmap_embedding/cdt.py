"""Read and persist Cell Map Clustered Data Table (CDT) profiles."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HEADER_ROWS = 6
METADATA_COLUMNS = 6
EXPECTED_HEADER_MARKERS = ("GID", "AID", "ORF", "Name", "Label", "EWEIGHT")


@dataclass(frozen=True)
class PreparedProfiles:
    """A rectangular query-strain by array-strain epsilon profile matrix."""

    matrix: np.ndarray
    observed_mask: np.ndarray
    row_strain: np.ndarray
    row_orf: np.ndarray
    row_name: np.ndarray
    row_label: np.ndarray
    col_strain: np.ndarray
    col_orf: np.ndarray
    col_name: np.ndarray
    col_label: np.ndarray
    source_path: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    @property
    def observed_fraction(self) -> float:
        return float(self.observed_mask.mean())


def _read_header(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        rows = []
        for _ in range(HEADER_ROWS):
            try:
                rows.append(next(reader))
            except StopIteration as exc:
                raise ValueError(f"{path} ended before the six CDT header rows.") from exc

    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"Inconsistent CDT header widths: {sorted(widths)}")
    observed_markers = tuple(row[0] for row in rows)
    if observed_markers != EXPECTED_HEADER_MARKERS:
        raise ValueError(
            "Unexpected CDT header markers. "
            f"Expected {EXPECTED_HEADER_MARKERS}, found {observed_markers}."
        )
    return rows


def _as_text(values: pd.Series) -> np.ndarray:
    return values.fillna("").astype(str).to_numpy(dtype=str)


def read_cdt(path: str | Path, missing_strategy: str = "zero") -> PreparedProfiles:
    """Parse a Cell Map CDT while preserving a mask of observed epsilon cells.

    Parameters
    ----------
    path:
        Path to a Cell Map ``.cdt`` file.
    missing_strategy:
        Currently ``"zero"`` only. Empty cells are replaced with the neutral
        epsilon baseline after the observation mask has been saved.
    """

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if missing_strategy != "zero":
        raise ValueError("Only missing_strategy='zero' is currently supported.")

    header = _read_header(source)
    width = len(header[0])
    if width <= METADATA_COLUMNS:
        raise ValueError("CDT does not contain any numeric interaction columns.")

    dtypes: dict[int, str] = {
        index: ("string" if index < METADATA_COLUMNS else "float32")
        for index in range(width)
    }
    frame = pd.read_csv(
        source,
        sep="\t",
        skiprows=HEADER_ROWS,
        header=None,
        names=list(range(width)),
        dtype=dtypes,
        keep_default_na=True,
        na_values=[""],
        low_memory=False,
    )
    if frame.empty:
        raise ValueError("CDT contains no query-profile rows.")

    numeric = frame.iloc[:, METADATA_COLUMNS:].to_numpy(
        dtype=np.float32, na_value=np.nan
    )
    observed_mask = np.isfinite(numeric)
    matrix = np.nan_to_num(numeric, copy=True, nan=0.0)

    if not np.isfinite(matrix).all():
        raise ValueError("The numeric matrix contains non-finite values after parsing.")

    return PreparedProfiles(
        matrix=matrix,
        observed_mask=observed_mask,
        row_strain=_as_text(frame.iloc[:, 1]),
        row_orf=_as_text(frame.iloc[:, 2]),
        row_name=_as_text(frame.iloc[:, 3]),
        row_label=_as_text(frame.iloc[:, 4]),
        col_strain=np.asarray(header[0][METADATA_COLUMNS:], dtype=str),
        col_orf=np.asarray(header[2][METADATA_COLUMNS:], dtype=str),
        col_name=np.asarray(header[3][METADATA_COLUMNS:], dtype=str),
        col_label=np.asarray(header[4][METADATA_COLUMNS:], dtype=str),
        source_path=str(source),
    )


def save_prepared(profiles: PreparedProfiles, output_dir: str | Path) -> Path:
    """Save profiles, metadata, and a compact audit summary."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "profiles.npz"
    np.savez_compressed(
        archive,
        matrix=profiles.matrix.astype(np.float32, copy=False),
        observed_mask=profiles.observed_mask,
        row_strain=profiles.row_strain,
        row_orf=profiles.row_orf,
        row_name=profiles.row_name,
        row_label=profiles.row_label,
        col_strain=profiles.col_strain,
        col_orf=profiles.col_orf,
        col_name=profiles.col_name,
        col_label=profiles.col_label,
        source_path=np.asarray(profiles.source_path),
    )

    pd.DataFrame(
        {
            "strain": profiles.row_strain,
            "orf": profiles.row_orf,
            "name": profiles.row_name,
            "label": profiles.row_label,
        }
    ).to_csv(destination / "query_metadata.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "strain": profiles.col_strain,
            "orf": profiles.col_orf,
            "name": profiles.col_name,
            "label": profiles.col_label,
        }
    ).to_csv(destination / "array_metadata.tsv", sep="\t", index=False)

    observed_values = profiles.matrix[profiles.observed_mask]
    summary = {
        "source_path": profiles.source_path,
        "query_profiles": int(profiles.shape[0]),
        "array_features": int(profiles.shape[1]),
        "total_cells": int(profiles.matrix.size),
        "observed_cells": int(profiles.observed_mask.sum()),
        "observed_fraction": profiles.observed_fraction,
        "zero_imputed_cells": int((~profiles.observed_mask).sum()),
        "observed_epsilon_min": float(observed_values.min()),
        "observed_epsilon_max": float(observed_values.max()),
        "observed_epsilon_mean": float(observed_values.mean()),
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return archive


def load_prepared(path: str | Path) -> PreparedProfiles:
    """Load a ``profiles.npz`` artifact created by :func:`save_prepared`."""

    archive = Path(path)
    with np.load(archive, allow_pickle=False) as data:
        return PreparedProfiles(
            matrix=data["matrix"],
            observed_mask=data["observed_mask"],
            row_strain=data["row_strain"],
            row_orf=data["row_orf"],
            row_name=data["row_name"],
            row_label=data["row_label"],
            col_strain=data["col_strain"],
            col_orf=data["col_orf"],
            col_name=data["col_name"],
            col_label=data["col_label"],
            source_path=str(data["source_path"].item()),
        )

