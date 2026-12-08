"""Task 3: parallax-likelihood fits with DR3 (Lindegren+2021 Z5) and DR4 (tentative_parallax_bias).

    uv run python p2_dsct_pl_relations/scripts/fit_parallax.py
Inputs: results/dr3_match_tablea1.parquet, results/dr4_sample.parquet. Output: results/m0_*.csv, fig.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import model
from p2common import RESULTS
from tablea1 import load_tablea1


def dr3_zeropoint(df: pd.DataFrame) -> np.ndarray:
    """Lindegren+2021 Z5/Z6 offset (mas) from DR3 columns; NaN where the recipe does not apply."""
    from zero_point import zpt

    zpt.load_tables()
    out = np.full(len(df), np.nan)
    sol = df["astrometric_params_solved"].to_numpy()
    ok = np.isin(sol, (31, 95)) & df["phot_g_mean_mag"].between(6, 21).to_numpy()
    d = df[ok]
    out[ok] = zpt.get_zpt(d["phot_g_mean_mag"].to_numpy(float), d["nu_eff_used_in_astrometry"].to_numpy(float),
                          d["pseudocolour"].to_numpy(float), d["ecl_lat"].to_numpy(float),
                          d["astrometric_params_solved"].to_numpy(int), _warnings=False)
    return out


def build_sample() -> tuple[model.PLData, pd.DataFrame]:
    d = load_tablea1()
    s = d.stars
    m3 = pd.read_parquet(RESULTS / "dr3_match_tablea1.parquet")
    m4 = pd.read_parquet(RESULTS / "dr4_sample.parquet")
    m3 = m3.assign(z5=dr3_zeropoint(m3))
    s = (s.merge(m3[["name", "dr3_source_id", "parallax", "parallax_error", "z5", "ruwe", "sep_arcsec", "n_cand"]]
                 .rename(columns={"parallax": "plx3", "parallax_error": "e3", "ruwe": "ruwe3"}), on="name", how="left")
          .merge(m4[["name", "source_id", "parallax", "parallax_error", "tentative_parallax_bias", "ruwe",
                     "n_candidates", "probable_match"]]
                 .rename(columns={"parallax": "plx4", "parallax_error": "e4", "ruwe": "ruwe4",
                                  "tentative_parallax_bias": "bias4"}), on="name", how="left"))
    return d, s


def fit_case(d: model.PLData, s: pd.DataFrame, keep: np.ndarray, plx, err, bias, offset: bool, draws, tune, chains):
    idx = np.flatnonzero(keep)
    remap = {o: n for n, o in enumerate(idx)}
    st = s.iloc[idx].reset_index(drop=True).copy()
    st["plx"], st["plx_err"], st["plx_bias"] = plx[idx], err[idx], bias[idx]
    ob = d.obs[d.obs.star.isin(idx)].assign(star=lambda t: t.star.map(remap)).reset_index(drop=True)
    pd_ = model.PLData(st, ob, d.bands)
    idata = model.fit(model.build_model(pd_, "parallax", fit_plx_offset=offset), draws=draws, tune=tune, chains=chains)
    return idata


def tidy(idata, bands, label) -> pd.DataFrame:
    p = idata.posterior
    rows = []
    for j, b in enumerate(bands):
        r = {"case": label, "band": b}
        for k in ("alpha", "M0", "sigma_int"):
            x = p[k].isel(band=j).values.ravel()
            r[k], r[k + "_sd"] = x.mean(), x.std()
        if "dplx" in p:
            x = p["dplx"].values.ravel()
            r["dplx_uas"], r["dplx_sd_uas"] = 1e3 * x.mean(), 1e3 * x.std()
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d, s = build_sample()
    zero = np.zeros(len(s))
    ok3 = (s.plx3.notna() & s.z5.notna() & (s.sep_arcsec < 1.5)).to_numpy()
    ok4 = (s.plx4.notna() & s.bias4.notna()).to_numpy()
    both = ok3 & ok4
    print("DR3 ok", ok3.sum(), "DR4 ok", ok4.sum(), "both", both.sum())
    cases = [
        ("DR3 raw", s.plx3.to_numpy(), s.e3.to_numpy(), zero, False),
        ("DR3 Z5", s.plx3.to_numpy(), s.e3.to_numpy(), s.z5.fillna(0).to_numpy(), False),
        ("DR3 Z5 + dplx", s.plx3.to_numpy(), s.e3.to_numpy(), s.z5.fillna(0).to_numpy(), True),
        ("DR4 raw", s.plx4.to_numpy(), s.e4.to_numpy(), zero, False),
        ("DR4 bias", s.plx4.to_numpy(), s.e4.to_numpy(), s.bias4.fillna(0).to_numpy(), False),
        ("DR4 bias + dplx", s.plx4.to_numpy(), s.e4.to_numpy(), s.bias4.fillna(0).to_numpy(), True),
    ]
    res, meta = [], {"n_both": int(both.sum())}
    good = both & (s.ruwe4 < 1.4).to_numpy() & (s.ruwe3 < 1.4).to_numpy()
    meta["n_ruwe_ok"] = int(good.sum())
    cases += [(f"{l} [RUWE<1.4]", p_, e_, b_, o_) for l, p_, e_, b_, o_ in
              (cases[1], cases[2], cases[4], cases[5])]
    for label, plx, err, bias, off in cases:
        t0 = time.time()
        keep = good if "RUWE" in label else both
        # dplx mixes slowly (degenerate with the M0s): R-hat(dplx) was 1.11 (DR4) at 1500/1000, 1.008 at 6000/8000
        draws, tune = (8000, 6000) if off else (1000, 1500)
        idata = fit_case(d, s, keep, plx, err, bias, off, draws=draws, tune=tune, chains=4)
        res.append(tidy(idata, d.bands, label))
        meta[label] = {"rhat": model.max_rhat(idata), "draws": draws, "tune": tune, "sec": time.time() - t0}  # rhat incl. dplx
        print(label, meta[label], flush=True)
    out = pd.concat(res)
    out.to_csv(RESULTS / "m0_parallax_fits.csv", index=False)
    json.dump(meta, open(RESULTS / "m0_parallax_fits.json", "w"), indent=1)
    piv = out.pivot(index="band", columns="case", values="M0").loc[d.bands]
    print(piv.round(4).to_string())
