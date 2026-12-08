"""Experiment 1c: refit M0 and scatter with a quality cut and/or a 15 uas floor (DR4 and DR3).

    uv run python p2_dsct_pl_relations/scripts/exp1c_cut_refit.py
Cut: RUWE < 1.1 in both releases, 5/6-parameter solutions, astrometric_excess_noise < 0.05 mas (DR4).
"""
import numpy as np
import pandas as pd

import model
from exp_common import build_full
from fit_parallax import tidy
from p2common import RESULTS
from p2exp import subset_plxdata, pull_table

if __name__ == "__main__":
    d, s, both = build_full()
    cut = both & ((s.ruwe4 < 1.1) & (s.ruwe3 < 1.1) & s.astrometric_params.isin([31, 95])
                  & (s.astrometric_excess_noise < 0.05)).to_numpy()
    print("cut keeps", cut.sum(), "of", both.sum())
    t = pull_table(s[cut].assign(diff=s["diff"] * 1e3, e3=s.e3 * 1e3, e4=s.e4 * 1e3), "g_mag", [0, 22])
    print(t.round(2).to_string(index=False))
    out = []
    for rel in ("DR4", "DR3"):
        p, e, b = ((s.plx4, s.e4, s.bias4) if rel == "DR4" else (s.plx3, s.e3, s.z5))
        for lab, keep, f in (("all", both, 0), ("cut", cut, 0), ("all", both, 15), ("cut", cut, 15)):
            pdat = subset_plxdata(d, s, keep, p.to_numpy(), e.to_numpy(), b.fillna(0).to_numpy())
            idata = model.fit(model.build_model(pdat, "parallax", plx_floor=f / 1e3), draws=800, tune=1200, chains=4)
            o = tidy(idata, pdat.bands, f"{rel} {lab} f={f}").assign(release=rel, sample=lab, f_uas=f, N=int(keep.sum()),
                                                                     rhat=model.max_rhat(idata))
            out.append(o)
            k = o[o.band == "Ks"].iloc[0]
            print(rel, lab, "N", int(keep.sum()), "f", f, "M0(Ks)=%.3f+-%.3f s(Ks)=%.3f alpha=%.3f rhat=%.3f" %
                  (k.M0, k.M0_sd, k.sigma_int, k.alpha, k.rhat), flush=True)
    pd.concat(out).to_csv(RESULTS / "exp1c_cut_refit.csv", index=False)
