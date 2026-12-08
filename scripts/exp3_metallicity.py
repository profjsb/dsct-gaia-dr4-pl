"""Experiment 3: DR4 metallicity vs LAMOST [Fe/H] (Table A.1) and a metallicity term in the P-L fit.

    uv run python p2_dsct_pl_relations/scripts/exp3_metallicity.py [plx_infl] [plx_floor_uas]
Writes results/exp3_feh_compare.csv and results/exp3_feh_fits.csv. DR4 parallax - tentative_parallax_bias,
mode='parallax'. beta_j multiplies (feh - pivot); feh is treated as exact, so the DR4 betas are attenuated by
its noise (see the README).
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import model
from exp_common import build_full
from fit_parallax import tidy
from p2common import RESULTS
from p2exp import robust_sd, subset_plxdata

FEH_LO, FEH_HI = -1.5, 0.8     # clip range for XP metallicities (fit input only)
PIVOT = -0.1


def compare(s: pd.DataFrame) -> pd.DataFrame:
    l = s[s.feh.notna()]
    rows = []
    for c in ("mh", "mh_gspphot", "feh_gspphot", "mh_gspspec_calib"):
        x = l[[c, "feh"]].dropna()
        dd = x[c] - x.feh
        y = x[(x.feh > -1) & (x.feh < 0.6) & (x[c] > FEH_LO)]
        sl = np.polyfit(y.feh, y[c], 1)
        rows.append({"column": c, "N": len(x), "median_diff": dd.median(), "robust_sd": robust_sd(dd),
                     "rms": float(np.sqrt(np.mean(dd**2))), "std_diff": dd.std(),
                     "spearman_clipped": spearmanr(y[c], y.feh)[0], "slope_clipped": sl[0],
                     "resid_rms_clipped": float(np.std(y[c] - np.polyval(sl, y.feh))), "N_clipped": len(y)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    infl = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    tag = "" if infl == 1.0 and floor == 0.0 else f"_k{infl}_f{floor}"
    d, s, both = build_full()
    cmp = compare(s[both])
    cmp.to_csv(RESULTS / "exp3_feh_compare.csv", index=False)
    print(cmp.round(3).to_string(index=False))
    s = s.assign(mh_clip=s.mh_gspphot.clip(FEH_LO, FEH_HI))
    xp_ok = both & s.mh_clip.notna().to_numpy()
    # same-star LAMOST vs XP comparison (and its no-feh baseline): stars with both metallicities
    lam = xp_ok & s.feh.notna().to_numpy()
    print("LAMOST subset in sample:", int((both & s.feh.notna().to_numpy()).sum()), " with XP too:", lam.sum(),
          " XP-ok:", xp_ok.sum())
    zero = np.zeros(len(s))
    cases = [("same-star no feh", lam, None), ("same-star LAMOST", lam, "feh"), ("same-star XP mh_gspphot", lam, "mh_clip"),
             ("all no feh", xp_ok, None), ("all XP mh_gspphot", xp_ok, "mh_clip")]
    out = []
    for lab, keep, col in cases:
        sc = s.assign(feh_fit=s[col] if col else 0.0)
        pdat = subset_plxdata(d, sc, keep, s.plx4.to_numpy(), s.e4.to_numpy(), s.bias4.fillna(0).to_numpy(),
                              extra_cols={"feh": sc.feh_fit.to_numpy()})
        m = model.build_model(pdat, "parallax", fit_feh=col is not None, feh_pivot=PIVOT,
                              plx_infl=infl, plx_floor=floor / 1e3)
        idata = model.fit(m, draws=1000, tune=1500, chains=4)
        o = tidy(idata, pdat.bands, lab)
        if col is not None:
            b = idata.posterior["beta_feh"]
            o["beta"] = [float(b.isel(band=j).mean()) for j in range(len(pdat.bands))]
            o["beta_sd"] = [float(b.isel(band=j).std()) for j in range(len(pdat.bands))]
        o["N"] = int(keep.sum())
        o["rhat"] = model.max_rhat(idata, optional=("dplx", "beta_feh"))  # beta_feh is published too
        out.append(o)
        print(lab, "N", keep.sum(), "rhat", round(o.rhat.iloc[0], 3), flush=True)
    res = pd.concat(out)
    res.to_csv(RESULTS / f"exp3_feh_fits{tag}.csv", index=False)
    print(res.pivot(index="band", columns="case", values="sigma_int").loc[d.bands].round(3).to_string())
    print(res[res.case.str.contains("LAMOST|XP")][["case", "band", "beta", "beta_sd", "M0"]].round(3).to_string(index=False))
