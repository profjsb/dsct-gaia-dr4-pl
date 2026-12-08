"""Summarise the Table 2 R_V scan (reproduce_table2.py runs) into one compact table.

The per-run tables are committed in results/. To rerun the scan instead (optional, about 15 s per run):
    for rv in 2.5 2.8 3.0 3.15 3.2 3.25 3.3 3.4 3.7; do
        uv run python p2_dsct_pl_relations/scripts/reproduce_table2.py --rv $rv --tag rv$rv; done
    uv run python p2_dsct_pl_relations/scripts/reproduce_table2.py --rv 3.1 --scatter-sd 2 --tag rv3.1_sc2
    uv run python p2_dsct_pl_relations/scripts/reproduce_table2.py --rv 3.1 --draws 1000 --tag final
then
    uv run python p2_dsct_pl_relations/scripts/summarize_rv_scan.py [--src DIR]
reads table2_repro_rv*.csv and table2_repro_final.csv (R_V = 3.1, HalfNormal(0.5)) from DIR (default results/)
and writes results/table2_rv_scan.csv with one row per run:
    slope_chi2     sum over the 11 bands of ((alpha - alpha_paper) / alpha_sd)^2
    mean_abs_dM0   mean |M0 - M0_paper| (mag);  mean_dM0 the signed mean
    max_abs_ds     max |sigma_int - sigma_int_paper|
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from p2common import RESULTS


def summarize_run(df: pd.DataFrame) -> dict:
    return {"slope_chi2": float(((df.d_alpha / df.alpha_sd) ** 2).sum()), "mean_abs_dM0": float(df.d_M0.abs().mean()),
            "mean_dM0": float(df.d_M0.mean()), "max_abs_ds": float(df.d_s.abs().max()), "n_bands": len(df)}


def parse_tag(name: str) -> tuple[float, float]:
    """(R_V, scatter prior sd) from a table2_repro_<tag>.csv name; 'final' is R_V 3.1, HalfNormal(0.5)."""
    if name == "table2_repro_final.csv":
        return 3.1, 0.5
    m = re.fullmatch(r"table2_repro_rv([\d.]+?)(?:_sc([\d.]+))?\.csv", name)
    if not m:
        raise ValueError(name)
    return float(m.group(1)), float(m.group(2) or 0.5)


def summarize(src: Path) -> pd.DataFrame:
    files = sorted(src.glob("table2_repro_rv*.csv")) + [src / "table2_repro_final.csv"]
    rows = []
    for f in files:
        rv, sc = parse_tag(f.name)
        rows.append({"rv": rv, "scatter_sd": sc, "run": f.stem.removeprefix("table2_repro_"),
                     **summarize_run(pd.read_csv(f))})
    return pd.DataFrame(rows).sort_values(["scatter_sd", "rv"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=RESULTS, help="directory holding the table2_repro_*.csv runs")
    out = summarize(ap.parse_args().src)
    out.to_csv(RESULTS / "table2_rv_scan.csv", index=False, float_format="%.4f")
    print(out.round(4).to_string(index=False))
