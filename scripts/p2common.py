"""Small helpers shared by the P2 scripts (no network here; tested in ../tests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

P2 = Path(__file__).resolve().parents[1]
INPUTS = P2 / "data_inputs"
RESULTS = P2 / "results"

# VizieR at CDS Strasbourg returned 404 for every request on 2026-12-02; the CfA mirror works.
VIZIER_SERVER = "vizier.cfa.harvard.edu"

LN10_5 = 5.0 / np.log(10.0)  # d(mu)/d(ln plx) magnitude, ~2.1715


def norm_name(name: str) -> str:
    """TMTS names appear as 'TMTSJ...' (Guo+2025, Lin+2023) and 'TMTS J...' (Guo+2024)."""
    return str(name).replace(" ", "").strip()


def plx_to_mu(plx_mas):
    """Distance modulus from parallax in mas (naive inversion, plx > 0)."""
    return 10.0 - 5.0 * np.log10(np.asarray(plx_mas, float))


def mu_to_plx(mu):
    return 10.0 ** ((10.0 - np.asarray(mu, float)) / 5.0)


def emod_to_poe(e_mod):
    """parallax_over_error implied by a first-order error on mu: e_mu = (5/ln10) sigma/plx."""
    return LN10_5 / np.asarray(e_mod, float)


def best_match(df: pd.DataFrame, key: str = "_q", sep: str = "_r") -> pd.DataFrame:
    """One row per input target: nearest counterpart, with the candidate count and the
    G-magnitude gap to the next candidate (large gap = unambiguous)."""
    if df.empty:
        return df.assign(n_candidates=pd.Series(dtype=int), dG_next=pd.Series(dtype=float))
    d = df.sort_values([key, sep]).copy()
    d["n_candidates"] = d.groupby(key)[key].transform("size")
    if "Gmag" in d:
        g2 = d.groupby(key)["Gmag"].transform(lambda s: s.iloc[1] if len(s) > 1 else np.nan)
        d["dG_next"] = g2 - d["Gmag"]
    return d.drop_duplicates(key).reset_index(drop=True)


def projected_pass(plx, e_plx, ratio: float, threshold: float = 10.0, bias=0.0):
    """Boolean mask of stars that would pass (plx - bias)/(ratio*e_plx) >= threshold.

    An estimate: assumes the DR4 parallax equals the DR3 one and only the error scales.
    """
    plx = np.asarray(plx, float) - np.asarray(bias, float)
    e = ratio * np.asarray(e_plx, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(plx / e, nan=-np.inf) >= threshold


def pick_colocated(plan: pd.DataFrame, n: int = 5) -> list[int]:
    """Choose up to n source_ids that share the fewest (file, row_group) pairs.

    ``plan`` has columns source_id, path, row_group (as from dr4kit.bulk.plan).
    Greedy: take the row group holding the most candidates first.
    """
    out: list[int] = []
    groups = plan.groupby(["path", "row_group"])["source_id"].apply(list)
    for _, sids in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        for s in sids:
            if len(out) < n and s not in out:
                out.append(int(s))
        if len(out) >= n:
            break
    return out
