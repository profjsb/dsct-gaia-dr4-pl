"""Experiment 1b: P-L scatter vs parallax-error inflation (floor f, factor k), DR4 and DR3 (Z5), 1,155 stars.

    uv run python p2_dsct_pl_relations/scripts/exp1b_inflation.py
Writes results/exp1b_inflation.csv. sigma_eff^2 = (k sigma)^2 + f^2.
"""
import numpy as np
import pandas as pd

import model
from exp_common import build_full
from fit_parallax import tidy
from p2common import RESULTS
from p2exp import subset_plxdata

if __name__ == "__main__":
    d, s, both = build_full()
    zero = np.zeros(len(s))
    runs = [("DR4", 1.0, f) for f in (0, 18, 30, 45, 60, 80)] + [("DR4", k, 0) for k in (1.5, 2.0, 3.0)] + \
           [("DR3", 1.0, f) for f in (0, 18, 30)] + [("DR3", 1.5, 0)]
    out = []
    for rel, k, f in runs:
        p, e, b = ((s.plx4, s.e4, s.bias4) if rel == "DR4" else (s.plx3, s.e3, s.z5))
        pdat = subset_plxdata(d, s, both, p.to_numpy(), e.to_numpy(), b.fillna(0).to_numpy())
        idata = model.fit(model.build_model(pdat, "parallax", plx_infl=k, plx_floor=f / 1e3), draws=800, tune=1200, chains=4)
        o = tidy(idata, pdat.bands, f"{rel} k={k} f={f}").assign(release=rel, k=k, f_uas=f, rhat=model.max_rhat(idata))
        out.append(o)
        ks = o[o.band == "Ks"].iloc[0]
        print(rel, k, f, "s(Ks)=%.3f  s_mean=%.3f  M0(Ks)=%.3f  alpha(Ks)=%.3f rhat=%.3f" %
              (ks.sigma_int, o.sigma_int[o.band != "W3"].mean(), ks.M0, ks.alpha, ks.rhat), flush=True)
    pd.concat(out).to_csv(RESULTS / "exp1b_inflation.csv", index=False)
