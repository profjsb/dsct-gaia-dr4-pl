"""Helpers for the 2026-12-03 experiments (pull diagnosis, Gaia bands, metallicity). No network.

    robust_sd, excess_sd, pull_table   -- DR4 vs DR3 parallax difference statistics
    nested_ok                          -- rows where the nested-error comparison is defined (e3 > e4)
    gaia_band_obs                      -- long-format G, BP, RP, Wesenheit rows for the P-L fit
    derived_wesenheit                  -- W_G slope and zero point from joint G, BP, RP posterior draws
    subset_plxdata                     -- PLData for a mask and a (plx, err, bias) choice
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import model
from model import WG_COEFF


def robust_sd(x) -> float:
    """1.4826 * MAD (NaNs dropped); NaN for fewer than 3 values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def nested_ok(e3, e4) -> np.ndarray:
    """True where the nested model's variance e3^2 - e4^2 is positive (and both errors are finite).

    Sources whose DR4 formal error is not smaller than the DR3 one have no defined nested variance; they are
    excluded from the nested pull and the nested excess (but kept in the independent-error comparison).
    """
    a, b = np.asarray(e3, float), np.asarray(e4, float)
    return np.isfinite(a) & np.isfinite(b) & (a**2 - b**2 > 0)


def zero_mad(z) -> float:
    """1.4826 * median |z| about a fixed centre of 0 (NaNs dropped); NaN for fewer than 3 values."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if len(z) < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(z)))


def excess_sd(diff, e3, e4, kind: str = "nested") -> float:
    """Robust excess scatter (an additive floor f) of a DR4 - DR3 parallax difference, same units as the inputs.

    Predicted variance per star if both errors are right: ``nested`` v_i = e3^2 - e4^2 (DR4 contains the DR3 data,
    rho = e4/e3); ``indep`` v_i = e3^2 + e4^2. After subtracting the median difference (in the input units), f^2
    solves zero_mad(diff_i / sqrt(v_i + f^2)) = 1, where zero_mad = 1.4826 median |z| about the fixed centre 0;
    that width falls monotonically with f^2, so the root is unique. Stars with different predicted widths are
    each standardised by their own width (a pooled width minus a median predicted
    variance is biased high when the v_i differ). Returns sign(f^2) sqrt(|f^2|); negative means the differences are
    tighter than predicted (f^2 is bounded below by -min v_i). A common offset is not read as scatter. The
    MAD-to-sigma factor assumes Gaussian-shaped residuals. For ``nested`` only rows with e3 > e4
    (``nested_ok``) are used. The excess is conditional on the assumed covariance: a weaker DR3-DR4 error
    correlation than rho = e4/e3 produces the same excess as an additive floor.
    """
    d, a, b = np.asarray(diff, float), np.asarray(e3, float), np.asarray(e4, float)
    ok = np.isfinite(d) & np.isfinite(a) & np.isfinite(b)
    if kind == "nested":
        ok &= nested_ok(a, b)
    d, a, b = d[ok], a[ok], b[ok]
    if len(d) < 3:
        return float("nan")
    v = a**2 + (-1 if kind == "nested" else 1) * b**2
    d = d - np.median(d)

    def width_minus_one(f2):
        return zero_mad(d / np.sqrt(v + f2)) - 1.0

    if width_minus_one(0.0) >= 0:
        hi = max(zero_mad(d) ** 2, float(v.max()))
        while width_minus_one(hi) > 0:
            hi *= 4
        f2 = brentq(width_minus_one, 0.0, hi, xtol=1e-10 * hi)
    else:
        lo = -float(v.min()) * (1 - 1e-9)
        f2 = lo if width_minus_one(lo) < 0 else brentq(width_minus_one, lo, 0.0, xtol=1e-10 * abs(lo))
    return float(np.sign(f2) * np.sqrt(abs(f2)))


def _pull(d: np.ndarray, den: np.ndarray) -> tuple[float, int]:
    """(zero_mad of (d - median d) / den, rows used) over the rows with a finite d and a finite positive den."""
    m = np.isfinite(d) & np.isfinite(den) & (den > 0)
    n = int(m.sum())
    if n < 3:
        return float("nan"), n
    return zero_mad((d[m] - np.median(d[m])) / den[m]), n


def pull_table(df: pd.DataFrame, col: str, bins, diff="diff", e3="e3", e4="e4") -> pd.DataFrame:
    """Per-bin robust pull widths of ``df[diff]`` and the nested excess scatter (units of the inputs).

    pull_nested: against sqrt(e3^2 - e4^2) (rho = e4/e3); pull_indep: against hypot(e3, e4) (rho = 0);
    pull_rho_m1: against e3 + e4 (rho = -1, the widest any correlation allows), so pull_rho_m1 > 1 needs extra
    scatter whatever the correlation. The MAD estimator's relative standard error is 1.17 / sqrt(rows used)
    (multiply by the pull): pull_se_rel for pull_indep and pull_rho_m1 (the smaller of their row counts, N_used),
    pull_nested_se_rel for pull_nested. std_rho_m1 is the plain (variance-based) standard deviation of the
    residuals behind pull_rho_m1, for checking the variance bound without the Gaussian-shape assumption. The nested pull and excess use only the ``N_nested`` rows
    with e3 > e4 (``nested_ok``); ``N`` counts all rows in the bin, all of which enter the other two pulls. Each
    pull uses the rows with a finite difference and denominator, and first subtracts the median difference of
    those rows (in the input units), so a common offset does not widen it.
    """
    rows = []
    cut = pd.cut(df[col], bins)
    for iv, g in df.groupby(cut, observed=True):
        d = g[diff].to_numpy(float)
        a, b = g[e3].to_numpy(float), g[e4].to_numpy(float)
        ok = nested_ok(a, b)
        pn, nn = _pull(d[ok], np.sqrt(a[ok]**2 - b[ok]**2))
        pi, ni = _pull(d, np.hypot(a, b))
        pm, nm = _pull(d, a + b)
        nu = min(ni, nm)
        m = np.isfinite(d) & np.isfinite(a + b) & (a + b > 0)
        sm = float(np.std((d[m] - np.median(d[m])) / (a + b)[m], ddof=1)) if m.sum() >= 3 else np.nan
        rows.append({"bin": str(iv), "N": len(g), "N_nested": int(ok.sum()), "N_used": nu,
                     "pull_nested": pn, "pull_indep": pi, "pull_rho_m1": pm, "std_rho_m1": sm,
                     "pull_se_rel": 1.17 / np.sqrt(nu) if nu else np.nan,
                     "pull_nested_se_rel": 1.17 / np.sqrt(nn) if nn else np.nan, "e4_over_e3": float(np.median(b / a)),
                     "excess": excess_sd(d, a, b)})
    return pd.DataFrame(rows)


def gaia_band_obs(stars: pd.DataFrame, mag_err: float = 0.01, bands=("G", "BP", "RP", "WG")) -> pd.DataFrame:
    """Long-format Gaia rows (star, band, mag, mag_err) from the DR4 mean magnitudes in ``stars``.

    Needs columns g_mag, bp_mag, rp_mag. WG = G - 1.90 (BP - RP), with the error combined from the three
    (assumed independent, each ``mag_err``). ``star`` is the positional index into ``stars``.
    """
    g, bp, rp = (stars[c].to_numpy(float) for c in ("g_mag", "bp_mag", "rp_mag"))
    cols = {"G": (g, mag_err), "BP": (bp, mag_err), "RP": (rp, mag_err),
            "WG": (g - WG_COEFF * (bp - rp), mag_err * np.sqrt(1 + 2 * WG_COEFF**2))}
    rows = []
    for b in bands:
        m, e = cols[b]
        ok = np.isfinite(m)
        rows.append(pd.DataFrame({"star": np.flatnonzero(ok), "band": b, "mag": m[ok], "mag_err": e}))
    return pd.concat(rows, ignore_index=True)


def derived_wesenheit(posterior, bands, coeff: float = WG_COEFF) -> dict:
    """W_G = G - coeff (BP - RP) slope and zero point from the joint posterior of a fit with G, BP and RP.

    ``posterior`` has ``alpha`` and ``M0`` with a ``band`` dimension ordered as ``bands``. Combining draws keeps
    their correlation, so W_G is not a fourth independent likelihood term built from the same photometry.
    The W_G intrinsic scatter is not defined by this combination (the per-band scatters are independent in the
    model), so none is returned.
    """
    j = {b: list(bands).index(b) for b in ("G", "BP", "RP")}
    out = {}
    for k in ("alpha", "M0"):
        x = {b: posterior[k].isel(band=i).values.ravel() for b, i in j.items()}
        w = x["G"] - coeff * (x["BP"] - x["RP"])
        out[k], out[k + "_sd"] = float(w.mean()), float(w.std())
    return out


def subset_plxdata(d: model.PLData, s: pd.DataFrame, keep, plx, err, bias, obs_extra=None, bands=None,
                   extra_cols: dict | None = None) -> model.PLData:
    """PLData for the stars in ``keep`` with the chosen parallax columns (arrays aligned to ``s``).

    ``obs_extra`` rows (star = positional index into ``s``) are appended to ``d.obs``; ``bands`` sets the band
    order (default ``d.bands`` plus any new bands); ``extra_cols`` are star columns (arrays aligned to ``s``).
    """
    idx = np.flatnonzero(np.asarray(keep, bool))
    remap = {o: n for n, o in enumerate(idx)}
    st = s.iloc[idx].reset_index(drop=True).copy()
    st["plx"], st["plx_err"], st["plx_bias"] = np.asarray(plx)[idx], np.asarray(err)[idx], np.asarray(bias)[idx]
    for k, v in (extra_cols or {}).items():
        st[k] = np.asarray(v)[idx]
    obs = d.obs if obs_extra is None else pd.concat([d.obs, obs_extra], ignore_index=True)
    if bands is None:
        bands = list(d.bands) + [b for b in pd.unique(obs.band) if b not in d.bands]
    ob = obs[obs.star.isin(idx)].assign(star=lambda t: t.star.map(remap)).reset_index(drop=True)
    return model.PLData(st, ob, list(bands))
