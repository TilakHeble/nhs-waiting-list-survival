"""Turn one RTT full CSV extract into provider x treatment function x pathway counts by weeks waited.

The extract has one row per provider x commissioner x treatment function x RTT part, with a column for every
one-week band of time waited ("Gt 00 To 01 Weeks SUM 1" ... "Gt 103 To 104 Weeks SUM 1") and an open top band
("Gt 104 Weeks SUM 1"). Commissioners are summed out.

RTT parts:
    Part_1A  completed pathways, admitted (treated as an inpatient or day case)
    Part_1B  completed pathways, non-admitted (treated in outpatients, or discharged)
    Part_2   incomplete pathways (still waiting at the end of the month)
    Part_2A  incomplete pathways with a decision to admit
    Part_3   new RTT periods (clock starts) in the month
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd

KEYS = ["provider_code", "provider_name", "provider_parent_code", "provider_parent_name",
        "part", "tf_code", "tf_name"]

RENAME = {
    "provider org code": "provider_code",
    "provider org name": "provider_name",
    "provider parent org code": "provider_parent_code",
    "provider parent name": "provider_parent_name",
    "rtt part type": "part",
    "treatment function code": "tf_code",
    "treatment function name": "tf_name",
    "total": "total",
    "patients with unknown clock start date": "unknown_start",
    "total all": "total_all",
}

BAND_RE = re.compile(r"^gt\s*0*(\d+)\s*to\s*0*(\d+)\s*weeks")
TOP_RE = re.compile(r"^gt\s*0*(\d+)\s*weeks")


def band_name(col: str) -> str | None:
    """'Gt 05 To 06 Weeks SUM 1' -> 'w005'; 'Gt 104 Weeks SUM 1' -> 'w104p'; anything else -> None."""
    c = col.strip().lower()
    m = BAND_RE.match(c)
    if m:
        return f"w{int(m.group(1)):03d}"
    m = TOP_RE.match(c)
    if m:
        return f"w{int(m.group(1)):03d}p"
    return None


def rename_columns(cols) -> dict[str, str]:
    out = {}
    for col in cols:
        b = band_name(col)
        if b:
            out[col] = b
        elif col.strip().lower() in RENAME:
            out[col] = RENAME[col.strip().lower()]
    return out


def band_cols(cols) -> list[str]:
    return sorted([c for c in cols if re.fullmatch(r"w\d{3}p?", c)], key=lambda c: (c.endswith("p"), c))


def parse_csv(f, month: str, chunksize: int = 200_000) -> pd.DataFrame:
    """Aggregate an RTT full CSV (path or file object) for one month."""
    parts = []
    mapping = None
    for chunk in pd.read_csv(f, chunksize=chunksize, low_memory=False):
        if mapping is None:
            mapping = rename_columns(chunk.columns)
            missing = {"provider_code", "part", "tf_code"} - set(mapping.values())
            if missing:
                raise ValueError(f"{month}: columns not found: {sorted(missing)}")
        chunk = chunk[list(mapping)].rename(columns=mapping)
        for k in KEYS:
            if k not in chunk:
                chunk[k] = ""
        num = [c for c in chunk.columns if c not in KEYS]
        chunk[num] = chunk[num].apply(pd.to_numeric, errors="coerce").fillna(0)
        chunk[KEYS] = chunk[KEYS].fillna("").astype(str).apply(lambda s: s.str.strip())
        parts.append(chunk.groupby(KEYS, as_index=False)[num].sum())
    df = pd.concat(parts).groupby(KEYS, as_index=False).sum()
    df.insert(0, "month", month)
    bands = band_cols(df.columns)
    other = [c for c in df.columns if c not in bands]
    num = [c for c in df.columns if c not in KEYS + ["month"]]
    df[num] = df[num].round().astype("int64")
    return fix_totals(df[other + bands])


def parse_zip(path: Path, month: str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError(f"no CSV inside {path.name}")
        frames = []
        for n in names:
            with z.open(n) as fh:
                frames.append(parse_csv(io.TextIOWrapper(fh, encoding="latin-1"), month))
    return pd.concat(frames).groupby(["month"] + KEYS, as_index=False).sum()


def fix_totals(df: pd.DataFrame) -> pd.DataFrame:
    """The extract's "Total" column is filled only for completed pathways; "Total All" is filled for every part.
    Make `total` the sum of the week bands (pathways with a known clock start) for every part."""
    df = df.copy()
    bands = band_cols(df.columns)
    df["total"] = df[bands].fillna(0).sum(axis=1).astype("int64")
    return df


def harmonise_top_band(df: pd.DataFrame) -> pd.DataFrame:
    """Months published with a lower open top band (e.g. 52+) force a common top band for the whole panel."""
    tops = [c for c in df.columns if c.endswith("p")]
    if len(tops) <= 1:
        return df
    cut = min(int(c[1:4]) for c in tops)
    over = [c for c in band_cols(df.columns) if int(c[1:4]) >= cut]
    df = df.copy()
    df[f"w{cut:03d}p"] = df[over].fillna(0).sum(axis=1).astype("int64")
    return df.drop(columns=[c for c in over if c != f"w{cut:03d}p"])
