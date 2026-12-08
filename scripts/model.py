"""Minimal PyMC version of the Guo+2025 multi-band P-L model, with a parallax-likelihood option.

    m_ij = mu_i + M0_j + alpha_j log10(P_i/P0) + E_i (a_j R_V + b_j) + eps_ij
    eps_ij ~ N(0, sigma_ij^2 + s_j^2)

Distance modes:
  "mu"        paper: mu_i ~ N(mu_Gaia_i, sigma_mu_i), mu_Gaia from the parallax (Guo+2025)
  "parallax"  suggested: plx_i - bias_i ~ N(10^((10 - mu_i)/5) + dplx, plx_err_i^2 + bias_err_i^2),
              with a weak prior on mu_i and an optional global residual offset dplx.
              bias_i is DR4 gaia_source.tentative_parallax_bias (subtract it: ESA).

Photometry is long format (one row per star x band), so missing bands need no special case.
Not the authors' code (no URL in the paper). Unstated settings (R_V, scatter prior, chains)
are arguments here.

    uv run python p2_dsct_pl_relations/scripts/model.py   # synthetic recovery in both modes
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Effective wavelengths (micron). PS1: Tonry+2012; 2MASS: Cohen+2003; WISE: Wright+2010; Gaia: Jordi+2010
# (Gaia bands are broad and colour dependent; treat their coefficients as approximate).
LAMBDA_EFF = {
    "g": 0.481, "r": 0.617, "i": 0.752, "z": 0.866, "y": 0.962,
    "J": 1.235, "H": 1.662, "Ks": 2.159,
    "W1": 3.353, "W2": 4.603, "W3": 11.56,
    "G": 0.622, "BP": 0.511, "RP": 0.777,
}
# Reddening-free bands: A/E(B-V) = 0. "WG" is the Gaia Wesenheit magnitude G - 1.90 (BP - RP) (Ripepi+2019).
REDDENING_FREE = {"WG": 0.0}
WG_COEFF = 1.90
# Guo+2025 Table 2 (slope, zero point, intrinsic scatter): the DR3 baseline to beat.
TABLE2 = {
    "g": (-2.8834, 1.9464, 0.200), "r": (-3.0920, 1.8359, 0.174), "i": (-3.0955, 1.8767, 0.171),
    "z": (-3.1868, 1.9235, 0.149), "y": (-3.2663, 1.8875, 0.139), "J": (-3.3377, 1.1479, 0.149),
    "H": (-3.3877, 1.0263, 0.153), "Ks": (-3.3903, 0.9958, 0.151), "W1": (-3.3864, 0.9758, 0.157),
    "W2": (-3.3810, 1.0053, 0.161), "W3": (-3.2068, 0.8964, 0.298),
}
P0_HOURS = 2.23


def ccm89_ab(lam_um):
    """Cardelli, Clayton & Mathis (1989) a(x), b(x); A_lambda/E(B-V) = a R_V + b.

    IR branch (x < 1.1 /um) is the CCM power law; below x = 0.3 (W1-W3) it is an
    extrapolation outside CCM's stated range.
    """
    x = 1.0 / np.atleast_1d(np.asarray(lam_um, float))
    a, b = np.empty_like(x), np.empty_like(x)
    ir = x < 1.1
    a[ir], b[ir] = 0.574 * x[ir] ** 1.61, -0.527 * x[ir] ** 1.61
    op = (x >= 1.1) & (x <= 3.3)
    y = x[op] - 1.82
    a[op] = (1 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4
             + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7)
    b[op] = (1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4
             - 0.62251 * y**5 + 5.30260 * y**6 - 2.09002 * y**7)
    if np.any(x > 3.3):
        raise ValueError("UV branch not implemented")
    return a, b


def ext_coeff(bands, rv: float = 3.1):
    """A_band / E(B-V) for each band; reddening-free bands (REDDENING_FREE) get their fixed value."""
    bands = list(bands)
    out = np.zeros(len(bands))
    norm = [k for k in bands if k not in REDDENING_FREE]
    if norm:
        a, b = ccm89_ab([LAMBDA_EFF[k] for k in norm])
        vals = dict(zip(norm, a * rv + b))
    else:
        vals = {}
    for i, k in enumerate(bands):
        out[i] = REDDENING_FREE[k] if k in REDDENING_FREE else vals[k]
    return out


@dataclass
class PLData:
    stars: pd.DataFrame  # period_h, ebv, ebv_err, and (mu, mu_err) or (plx, plx_err[, plx_bias, plx_bias_err])
    obs: pd.DataFrame    # star (int index into stars), band (str), mag, mag_err
    bands: list[str]


def build_model(d: PLData, mode: str = "mu", rv: float = 3.1, p0_hours: float = P0_HOURS,
                mu_bounds=(4.0, 18.0), fit_plx_offset: bool = False, scatter_sd: float = 0.5,
                fit_feh: bool = False, feh_pivot: float = 0.0, plx_infl: float = 1.0, plx_floor: float = 0.0):
    """PyMC model. ``fit_feh`` adds beta_j (feh_i - feh_pivot) per band, using the ``feh`` column of
    ``d.stars`` (feh treated as exact; stars with NaN feh must be dropped by the caller).
    ``plx_infl``/``plx_floor`` (mas) inflate the parallax error: sigma_eff^2 = (infl*plx_err)^2 + floor^2 + bias_err^2."""
    import pymc as pm

    s, o = d.stars, d.obs
    nb, ns = len(d.bands), len(s)
    bidx = o["band"].map({b: k for k, b in enumerate(d.bands)}).to_numpy()
    sidx = o["star"].to_numpy()
    logp = np.log10(s["period_h"].to_numpy() / p0_hours)
    R = ext_coeff(d.bands, rv)
    coords = {"band": d.bands, "star": np.arange(ns)}
    with pm.Model(coords=coords) as m:
        alpha = pm.Normal("alpha", 0.0, 5.0, dims="band")
        M0 = pm.Normal("M0", 0.0, 3.0, dims="band")
        sint = pm.HalfNormal("sigma_int", scatter_sd, dims="band")
        ebv = pm.TruncatedNormal("ebv", mu=s["ebv"].to_numpy(), sigma=s["ebv_err"].to_numpy(),
                                 lower=0.0, dims="star")
        if mode == "mu":
            mu = pm.Normal("mu", s["mu"].to_numpy(), s["mu_err"].to_numpy(), dims="star")
        elif mode == "parallax":
            mu = pm.Uniform("mu", *mu_bounds, dims="star",
                            initval=np.clip(10 - 5 * np.log10(np.clip(s["plx"].to_numpy(), 0.05, None)),
                                            mu_bounds[0] + 0.1, mu_bounds[1] - 0.1))
            bias = s.get("plx_bias", pd.Series(0.0, index=s.index)).fillna(0.0).to_numpy()
            berr = s.get("plx_bias_err", pd.Series(0.0, index=s.index)).fillna(0.0).to_numpy()
            dplx = pm.Normal("dplx", 0.0, 0.03) if fit_plx_offset else 0.0
            pm.Normal("plx_obs", mu=10 ** ((10 - mu) / 5) + dplx,
                      sigma=np.sqrt((plx_infl * s["plx_err"].to_numpy()) ** 2 + plx_floor**2 + berr**2),
                      observed=s["plx"].to_numpy() - bias, dims="star")
        else:
            raise ValueError(mode)
        mpred = mu[sidx] + M0[bidx] + alpha[bidx] * logp[sidx] + ebv[sidx] * R[bidx]
        if fit_feh:
            beta = pm.Normal("beta_feh", 0.0, 1.0, dims="band")
            feh = s["feh"].to_numpy(float) - feh_pivot
            mpred = mpred + beta[bidx] * feh[sidx]
        pm.Normal("mag", mpred, pm.math.sqrt(o["mag_err"].to_numpy() ** 2 + sint[bidx] ** 2),
                  observed=o["mag"].to_numpy())
    return m


def simulate(n_stars: int = 200, bands=("r", "J", "Ks", "W1"), seed: int = 1, frac_missing: float = 0.1,
             plx_frac_err: float = 0.06, plx_bias: float = 0.0, rv: float = 3.1) -> tuple[PLData, dict]:
    """Synthetic sample with Table 2 coefficients as truth."""
    rng = np.random.default_rng(seed)
    bands = list(bands)
    dist_kpc = rng.uniform(0.4, 3.0, n_stars)
    plx_true = 1.0 / dist_kpc
    mu_true = 10 - 5 * np.log10(plx_true)
    period = np.exp(rng.normal(np.log(P0_HOURS), 0.35, n_stars))
    ebv = rng.gamma(2.0, 0.08, n_stars)
    plx_err = plx_frac_err * plx_true
    plx_obs = plx_true + plx_bias + rng.normal(0, plx_err)
    good = plx_obs > 0
    mu_obs = 10 - 5 * np.log10(np.where(good, plx_obs, np.nan))
    mu_err = 5 / np.log(10) * plx_err / np.abs(plx_obs)
    stars = pd.DataFrame({"period_h": period, "ebv": np.clip(ebv + rng.normal(0, 0.02, n_stars), 0, None),
                          "ebv_err": 0.02, "mu": mu_obs, "mu_err": mu_err,
                          "plx": plx_obs, "plx_err": plx_err, "plx_bias": plx_bias, "plx_bias_err": 0.0})
    R = ext_coeff(bands, rv)
    rows = []
    for j, b in enumerate(bands):
        a, m0, sc = TABLE2[b]
        mag_err = 0.02
        mag = (mu_true + m0 + a * np.log10(period / P0_HOURS) + ebv * R[j]
               + rng.normal(0, sc, n_stars) + rng.normal(0, mag_err, n_stars))
        keep = rng.uniform(size=n_stars) > frac_missing
        rows.append(pd.DataFrame({"star": np.arange(n_stars)[keep], "band": b, "mag": mag[keep], "mag_err": mag_err}))
    obs = pd.concat(rows, ignore_index=True)
    # drop stars with non-positive parallax (they fail any plx/sigma cut anyway) and reindex
    keep_idx = np.flatnonzero(good)
    remap = {old: new for new, old in enumerate(keep_idx)}
    stars = stars.iloc[keep_idx].reset_index(drop=True)
    obs = obs[obs.star.isin(keep_idx)].assign(star=lambda t: t.star.map(remap)).reset_index(drop=True)
    truth = {"alpha": np.array([TABLE2[b][0] for b in bands]), "M0": np.array([TABLE2[b][1] for b in bands]),
             "sigma_int": np.array([TABLE2[b][2] for b in bands])}
    return PLData(stars, obs, bands), truth


def fit(model, draws: int = 1000, tune: int = 1000, chains: int = 2, seed: int = 0, **kw):
    import pymc as pm

    with model:
        return pm.sample(draws=draws, tune=tune, chains=chains, cores=chains, random_seed=seed,
                         progressbar=False, **kw)


def max_rhat(idata, var_names=("alpha", "M0", "sigma_int"), optional=("dplx",)) -> float:
    """Largest R-hat over the named variables plus any ``optional`` ones present in the posterior (the residual
    parallax offset ``dplx`` by default). Works with arviz 0.x Dataset and 1.x DataTree."""
    import arviz as az

    var_names = list(var_names) + [v for v in optional if v in idata.posterior and v not in var_names]
    r = az.rhat(idata, var_names=var_names)
    ds = r.to_dataset() if hasattr(r, "to_dataset") else r
    return float(max(float(ds[v].max()) for v in var_names))


def summarize(idata, truth: dict) -> pd.DataFrame:
    post = idata.posterior
    bands = list(post.coords["band"].values)
    out = []
    for k in ("alpha", "M0", "sigma_int"):
        mean = post[k].mean(("chain", "draw")).values
        sd = post[k].std(("chain", "draw")).values
        for j, b in enumerate(bands):
            out.append({"param": k, "band": b, "truth": truth[k][j], "mean": mean[j], "sd": sd[j],
                        "z": (mean[j] - truth[k][j]) / sd[j]})
    return pd.DataFrame(out)


if __name__ == "__main__":
    d, truth = simulate(n_stars=300, plx_bias=0.02)
    for mode in ("mu", "parallax"):
        # the parallax mode is given the true bias; the mu mode (paper) ignores it
        idata = fit(build_model(d, mode=mode))
        print(f"\n== mode={mode}  max R-hat={max_rhat(idata):.3f}")
        print(summarize(idata, truth).round(4).to_string(index=False))
