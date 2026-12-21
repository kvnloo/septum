"""Input loaders for standard subcellular spatial transcriptomics formats."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

_UNASSIGNED_STRS = (
    "", "0", "-1", "0.0", "-1.0", "UNASSIGNED", "None", "nan", "NaN", "NA", "<NA>",
)


def _decode_str_with_missing(series, pd) -> tuple[np.ndarray, np.ndarray]:
    """Decode a pandas Series to a pure-str object array and boolean missing mask."""
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.bool_)
    is_na = series.isna().to_numpy(dtype=np.bool_)
    out = np.full(n, "", dtype=object)
    valid = ~is_na
    if not np.any(valid):
        return out, is_na

    non_null = series.loc[valid]
    if isinstance(non_null.dtype, pd.CategoricalDtype):
        cats = np.array(
            [
                c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
                for c in non_null.cat.categories
            ],
            dtype=object,
        )
        arr = cats[non_null.cat.codes.to_numpy()]
    else:
        inferred = pd.api.types.infer_dtype(non_null, skipna=True)
        if inferred == "string":
            arr = non_null.to_numpy(dtype=object)
        elif inferred == "bytes":
            if non_null.dtype == object:
                arr = non_null.str.decode("utf-8").to_numpy(dtype=object)
            else:
                raw = non_null.to_numpy(dtype=object)
                arr = np.array([v.decode("utf-8") for v in raw], dtype=object)
        elif non_null.dtype == object:
            raw = non_null.to_numpy(dtype=object)
            arr = np.array(
                [v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in raw],
                dtype=object,
            )
        else:
            arr = non_null.astype(str).to_numpy(dtype=object)
    out[valid] = arr
    return out, is_na


def _load_finite_float_col(df, col: str, label: str) -> np.ndarray:
    arr = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} column '{col}' contains missing or non-finite values.")
    return arr


def load_transcripts(
    path: str | os.PathLike[str],
    x_col: str | None = None,
    y_col: str | None = None,
    z_col: str | None = None,
    gene_col: str | None = None,
    prior_col: str | None = None,
    weight_col: str | None = None,
) -> dict[str, Any]:
    """Load a Parquet or CSV transcript table into arrays ready for :func:`septum.segment`.

    Auto-detects standard Xenium, CosMx, and MERFISH column names when omitted.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Transcript file not found: {p}")

    import pandas as pd
    suffixes = [s.lower() for s in p.suffixes]
    is_tsv = bool(suffixes) and (
        suffixes[-1] == ".tsv"
        or (len(suffixes) >= 2 and suffixes[-2] == ".tsv" and suffixes[-1] in (".gz", ".bz2", ".xz", ".zst"))
    )
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        df = pq.read_table(p).to_pandas()
    elif is_tsv:
        df = pd.read_csv(p, sep="\t")
    else:
        df = pd.read_csv(p)

    cols = set(df.columns)

    def pick(explicit, candidates, label, required=True):
        if explicit is not None:
            if explicit not in cols:
                raise ValueError(f"Requested {label} column '{explicit}' not in {sorted(cols)}")
            return explicit
        for c in candidates:
            if c in cols:
                return c
        if required:
            raise ValueError(f"Could not infer {label} column from {sorted(cols)}")
        return None

    xc = pick(x_col, ["x", "x_location", "global_x", "x_global_px"], "x")
    yc = pick(y_col, ["y", "y_location", "global_y", "y_global_px"], "y")
    zc = pick(z_col, ["z", "z_location", "global_z"], "z", required=False)
    gc = pick(gene_col, ["gene", "feature_name", "target", "gene_name"], "gene")
    pc = pick(prior_col, ["prior_cell_id", "nucleus_id"], "prior", required=False)
    wc = pick(weight_col, ["weight", "count", "umi"], "weight", required=False)

    g_str, g_na = _decode_str_with_missing(df[gc], pd)
    if np.any(g_na):
        raise ValueError(f"Gene column '{gc}' contains missing values.")
    gene_names, gene_id = np.unique(g_str, return_inverse=True)

    prior = None
    if pc is not None:
        raw_p = df[pc]
        if pd.api.types.is_bool_dtype(raw_p.dtype):
            raise ValueError(
                f"Prior column '{pc}' is boolean; expected integer or string cell IDs."
            )
        if pd.api.types.is_integer_dtype(raw_p.dtype):
            if pd.api.types.is_unsigned_integer_dtype(raw_p.dtype):
                mx = raw_p.max(skipna=True)
                if pd.notna(mx) and int(mx) > np.iinfo(np.int64).max:
                    raise ValueError(f"Prior column '{pc}' has IDs exceeding int64 range.")
            prior = np.maximum(raw_p.fillna(0).to_numpy(dtype=np.int64), 0)
        elif pd.api.types.is_float_dtype(raw_p.dtype):
            vals = raw_p.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.any(np.isinf(vals)):
                raise ValueError(f"Prior column '{pc}' contains non-finite values.")
            is_un = np.isnan(vals) | (vals <= 0.0)
            prior = np.zeros(len(df), dtype=np.int64)
            if np.any(~is_un):
                pos_vals = vals[~is_un]
                if np.any(np.floor(pos_vals) != pos_vals) or np.any(pos_vals >= float(1 << 63)):
                    raise ValueError(
                        f"Float prior column '{pc}' contains non-integer or out-of-range IDs."
                    )
                prior[~is_un] = pos_vals.astype(np.int64)
        else:
            ps, ps_na = _decode_str_with_missing(raw_p, pd)
            un = ps_na | np.isin(ps, _UNASSIGNED_STRS)
            prior = np.zeros(len(df), dtype=np.int64)
            if np.any(~un):
                _, inv = np.unique(ps[~un], return_inverse=True)
                prior[~un] = inv + 1
    elif "overlaps_nucleus" in cols and "cell_id" in cols:
        ov_s = df["overlaps_nucleus"]
        if pd.api.types.is_bool_dtype(ov_s.dtype):
            ov = ov_s.fillna(False).to_numpy(dtype=np.bool_)
        elif pd.api.types.is_numeric_dtype(ov_s.dtype):
            ov = ov_s.to_numpy(dtype=np.float64, na_value=np.nan) == 1.0
        else:
            ov_str, ov_na = _decode_str_with_missing(ov_s, pd)
            ov = np.zeros(len(ov_str), dtype=np.bool_)
            for idx_o, raw in enumerate(ov_str):
                if ov_na[idx_o]:
                    continue
                tok = raw.strip().lower()
                if tok in ("true", "1", "1.0"):
                    ov[idx_o] = True
                elif tok not in ("false", "0", "0.0", ""):
                    try:
                        if float(tok) == 1.0:
                            ov[idx_o] = True
                    except ValueError:
                        pass
            del ov_str, ov_na
        cs, cs_na = _decode_str_with_missing(df["cell_id"], pd)
        un = (~ov) | cs_na | np.isin(cs, _UNASSIGNED_STRS)
        prior = np.zeros(len(df), dtype=np.int64)
        if np.any(~un):
            _, inv = np.unique(cs[~un], return_inverse=True)
            prior[~un] = inv + 1

    x_arr = _load_finite_float_col(df, xc, "Coordinate")
    y_arr = _load_finite_float_col(df, yc, "Coordinate")
    z_arr = _load_finite_float_col(df, zc, "Coordinate") if zc is not None else None
    weights = _load_finite_float_col(df, wc, "Weight") if wc is not None else None
    return {
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "gene_id": gene_id.astype(np.int32),
        "gene_names": [str(g) for g in gene_names],
        "prior_cell_id": prior,
        "weights": weights,
    }
