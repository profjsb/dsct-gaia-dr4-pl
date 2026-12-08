"""Task 1: reproduce Guo+2025 Table 2 from Table A.1 with model.build_model(mode='mu').

    uv run python p2_dsct_pl_relations/scripts/reproduce_table2.py --rv 3.1 --scatter-sd 0.5 --tag base
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import model
from p2common import RESULTS
from tablea1 import load_tablea1


def compare(idata, bands) -> pd.DataFrame:
    post = idata.posterior
    rows = []
    for j, b in enumerate(bands):
        a0, m0, s0 = model.TABLE2[b]
        r = {"band": b}
        for k, ref in (("alpha", a0), ("M0", m0), ("sigma_int", s0)):
            x = post[k].isel(band=j).values.ravel()
            r[k], r[k + "_sd"], r[k + "_paper"] = x.mean(), x.std(), ref
        rows.append(r)
    df = pd.DataFrame(rows)
    df["d_alpha"] = df.alpha - df.alpha_paper
    df["d_M0"] = df.M0 - df.M0_paper
    df["d_s"] = df.sigma_int - df.sigma_int_paper
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rv", type=float, default=3.1)
    ap.add_argument("--scatter-sd", type=float, default=0.5)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=800)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    d = load_tablea1()
    print(len(d.stars), "stars", len(d.obs), "mags")
    t0 = time.time()
    idata = model.fit(model.build_model(d, "mu", rv=a.rv, scatter_sd=a.scatter_sd),
                      draws=a.draws, tune=a.tune, chains=a.chains)
    df = compare(idata, d.bands)
    rh = model.max_rhat(idata)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"table2_repro_{a.tag}.csv", index=False)
    print(f"{time.time()-t0:.0f}s  max rhat {rh:.3f}")
    print(df.round(4).to_string(index=False))
    print("mean |d_M0|", df.d_M0.abs().mean().round(4), " mean |d_alpha|", df.d_alpha.abs().mean().round(4))
    json.dump({"rv": a.rv, "scatter_sd": a.scatter_sd, "rhat": rh, "seconds": time.time() - t0,
               "mean_abs_d_M0": float(df.d_M0.abs().mean()), "mean_abs_d_alpha": float(df.d_alpha.abs().mean())},
              open(RESULTS / f"table2_repro_{a.tag}.json", "w"))
