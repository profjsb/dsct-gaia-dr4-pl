"""Experiment 2: add Gaia G, BP, RP and the Wesenheit W_G = G - 1.90 (BP - RP) to the DR4 P-L fit.

    uv run python p2_dsct_pl_relations/scripts/exp2_gaia_bands.py [plx_infl] [plx_floor_uas]
Writes results/exp2_gaia_bands.csv. Uses DR4 parallax - tentative_parallax_bias, mode='parallax'.

W_G is an exact function of G, BP and RP, so it never enters a fit together with them (that would count the same
photometry twice). Cases: the 11 paper bands; 11 + G, BP, RP, with W_G's slope and zero point derived from the
joint posterior draws (row "WG (derived)", no scatter); and 11 + W_G alone, which gives W_G its own scatter.
"""
import sys
import time

import numpy as np
import pandas as pd

import model
from exp_common import build_full
from fit_parallax import tidy
from p2common import RESULTS
from p2exp import derived_wesenheit, gaia_band_obs, subset_plxdata

if __name__ == "__main__":
    infl = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    tag = "" if infl == 1.0 and floor == 0.0 else f"_k{infl}_f{floor}"
    d, s, both = build_full()
    out = []
    for lab, ex in (("11 bands", None), ("11 + G BP RP", gaia_band_obs(s, bands=("G", "BP", "RP"))),
                    ("11 + WG", gaia_band_obs(s, bands=("WG",)))):
        t0 = time.time()
        pdat = subset_plxdata(d, s, both, s.plx4.to_numpy(), s.e4.to_numpy(), s.bias4.fillna(0).to_numpy(), obs_extra=ex)
        m = model.build_model(pdat, "parallax", plx_infl=infl, plx_floor=floor / 1e3)
        idata = model.fit(m, draws=1000, tune=1500, chains=4)
        o = tidy(idata, pdat.bands, lab)
        if "G" in pdat.bands:
            o = pd.concat([o, pd.DataFrame([{"case": lab, "band": "WG (derived)",
                                             **derived_wesenheit(idata.posterior, pdat.bands)}])], ignore_index=True)
        o["rhat"] = model.max_rhat(idata)
        out.append(o)
        print(lab, "rhat", o.rhat.iloc[0], "sec", round(time.time() - t0), flush=True)
    o = pd.concat(out, ignore_index=True)
    o.to_csv(RESULTS / f"exp2_gaia_bands{tag}.csv", index=False)
    print(o[["case", "band", "alpha", "alpha_sd", "M0", "M0_sd", "sigma_int"]].round(3).to_string(index=False))
