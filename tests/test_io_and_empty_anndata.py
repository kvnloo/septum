"""Regression tests for string/binary overlaps_nucleus, TSV loading, and 0-cell AnnData dtypes."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from septum.io import load_transcripts
from septum.result import SegmentationResult


def test_load_transcripts_string_and_binary_overlaps_nucleus(tmp_path: Path):
    pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    p_str = tmp_path / "xenium_str.parquet"
    pq.write_table(pa.table({
        "x": pa.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        "y": pa.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        "gene": pa.array(["G0", "G1", "G0", "G1", "G0", "G1", "G0"]),
        "overlaps_nucleus": pa.array(["True", "False", "true", "1", "1.9", "1.00", "1e0"]),
        "cell_id": pa.array(["c1", "c1", "c2", "c3", "c4", "c5", "c6"]),
    }), p_str)
    d_str = load_transcripts(p_str)["prior_cell_id"]
    assert d_str[0] > 0 and d_str[1] == 0 and d_str[2] > 0 and d_str[3] > 0 and d_str[4] == 0
    assert d_str[5] > 0 and d_str[6] > 0

    p_bin = tmp_path / "xenium_bin.parquet"
    pq.write_table(pa.table({
        "x": pa.array([0.0, 1.0, 2.0, 3.0]),
        "y": pa.array([0.0, 1.0, 2.0, 3.0]),
        "gene": pa.array([b"G0", b"G1", b"G0", b"G1"], type=pa.binary()),
        "overlaps_nucleus": pa.array([b"True", b"False", b"1", None], type=pa.binary()),
        "cell_id": pa.array([b"c1", b"c1", b"c2", b"c3"], type=pa.binary()),
    }), p_bin)
    d_bin = load_transcripts(p_bin)["prior_cell_id"]
    assert d_bin[0] > 0 and d_bin[1] == 0 and d_bin[2] > 0 and d_bin[3] == 0


def test_load_transcripts_tsv_and_tsv_gz(tmp_path: Path):
    pytest.importorskip("pandas")
    content = "x\ty\tgene\n0.5\t1.5\tG0\n2.5\t3.5\tG1\n"
    p_tsv = tmp_path / "transcripts.tsv"
    p_tsv.write_text(content, encoding="utf-8")
    p_gz = tmp_path / "transcripts.tsv.gz"
    with gzip.open(p_gz, "wt", encoding="utf-8") as f:
        f.write(content)

    for path in (p_tsv, p_gz):
        d = load_transcripts(path)
        np.testing.assert_allclose(d["x"], [0.5, 2.5])
        assert d["gene_names"] == ["G0", "G1"]

    # Non-trailing ".tsv" in filename must still parse as CSV
    p_csv = tmp_path / "x.tsv.bak.csv"
    p_csv.write_text("x,y,gene\n0.5,1.5,G0\n2.5,3.5,G1\n", encoding="utf-8")
    d_csv = load_transcripts(p_csv)
    np.testing.assert_allclose(d_csv["x"], [0.5, 2.5])
    assert d_csv["gene_names"] == ["G0", "G1"]


def test_zero_cell_anndata_preserves_numeric_obs_dtypes(tmp_path: Path):
    ad = pytest.importorskip("anndata")
    pytest.importorskip("pandas")
    res = SegmentationResult(
        cell_id=np.zeros(4, dtype=np.int64),
        posterior=np.ones(4, dtype=np.float64),
        diagnostics={"n_cells": 0},
        gene_names=("G0", "G1"),
    )
    x = np.arange(4, dtype=np.float64)
    y = np.arange(4, dtype=np.float64)
    z = np.arange(4, dtype=np.float64)
    gid = np.array([0, 1, 0, 1], dtype=np.int32)

    h5 = tmp_path / "empty_3d.h5ad"
    res.save_anndata(h5, x=x, y=y, z=z, gene_id=gid)
    adata = ad.read_h5ad(h5)
    assert adata.shape == (0, 2)
    assert adata.obs["cell_id"].dtype == np.int64
    for col in ("x_centroid", "y_centroid", "z_centroid", "total_counts", "mean_posterior"):
        assert adata.obs[col].dtype == np.float64
