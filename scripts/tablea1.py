"""Loader: Guo+2025 Table A.1 (VizieR J/A+A/699/A115/tablea1) -> model.PLData."""

from __future__ import annotations

import numpy as np
import pandas as pd

from model import PLData
from p2common import INPUTS, norm_name

BANDS = ["g", "r", "i", "z", "y", "J", "H", "Ks", "W1", "W2", "W3"]
# VizieR column stems: g -> gmag, Ks -> Ksmag, W1 -> W1mag
COL = {b: f"{b}mag" for b in BANDS}
MAG_ERR_FLOOR = 1e-3   # VizieR gives 0.0 for a few errors; a zero sigma breaks the likelihood
EBV_ERR_FLOOR = 1e-3


def load_tablea1(path=None, bands=BANDS, min_bands: int = 1) -> PLData:
    """Read Table A.1 into PLData (mode='mu' columns: period_h, ebv, ebv_err, mu, mu_err).

    Extra star columns kept for later steps: name, ra, dec, type, feh, feh_err.
    Non-finite magnitudes drop out of the long ``obs`` table; errors are floored.
    """
    t = pd.read_csv(path or INPUTS / "guo2025_tablea1.csv")
    stars = pd.DataFrame({
        "name": t["Name"].map(norm_name), "type": t["Type"], "ra": t["RAJ2000"], "dec": t["DEJ2000"],
        "period_h": t["Per"], "mu": t["MOD"], "mu_err": t["e_MOD"],
        "ebv": t["E(B-V)"], "ebv_err": t["e_E(B-V)"].clip(lower=EBV_ERR_FLOOR),
        "feh": t["[Fe/H]"], "feh_err": t["e_[Fe/H]"],
    })
    rows = []
    for b in bands:
        m, e = t[COL[b]], t["e_" + COL[b]]
        ok = np.isfinite(m) & np.isfinite(e)
        rows.append(pd.DataFrame({"star": np.flatnonzero(ok), "band": b, "mag": m[ok].to_numpy(),
                                  "mag_err": e[ok].clip(lower=MAG_ERR_FLOOR).to_numpy()}))
    obs = pd.concat(rows, ignore_index=True)
    # keep stars with at least min_bands bands, reindex
    n = obs.groupby("star").size()
    keep = n.index[n >= min_bands].to_numpy()
    remap = {old: new for new, old in enumerate(keep)}
    obs = obs[obs.star.isin(keep)].assign(star=lambda x: x.star.map(remap)).reset_index(drop=True)
    stars = stars.iloc[keep].reset_index(drop=True)
    return PLData(stars, obs, list(bands))
