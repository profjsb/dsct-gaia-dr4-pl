"""Fast maximum-likelihood version of the multi-band P-L fit, with a parallax-error inflation model.

For each star the distance modulus mu is marginalised analytically: the photometry says
r_ij = m_ij - M0_j - alpha_j log10(P_i/P0) - E_i R_j = mu_i + eps_ij, eps_ij ~ N(0, mag_err^2 + s_j^2),
and the parallax says mu_i ~ N(mu0_i, sigma_mu_i^2), mu0 = 10 - 5 log10(plx - bias),
sigma_mu = (5/ln10) sigma_eff / (plx - bias), sigma_eff^2 = (k sigma)^2 + f^2 (k = inflation, f = floor, mas).
This is the Gaussian (linearised) twin of ``model.build_model(mode="mu")`` and is valid for plx/sigma >~ 5.
E(B-V) is held at its map value (or marginalised, ``free_ebv=True``). It runs in seconds, so it is used to scan inflation models
(PyMC is kept for the headline fits).

    from ml_fit import fit_ml, make_mldata
    md = make_mldata(stars, obs, bands)            # PLData-style stars / long-format obs
    plxc = stars.plx.to_numpy() - stars.plx_bias.to_numpy()
    res = fit_ml(md, plxc, stars.plx_err.to_numpy(), inflate=True)   # res["M0"], res["alpha"], res["s"], res["k"], res["f_uas"]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from model import P0_HOURS, ext_coeff
from scipy.optimize import minimize

LN10_5 = 5.0 / np.log(10.0)


@dataclass
class MLData:
    star: np.ndarray      # int index into the star arrays, one per observation
    band: np.ndarray      # int band index per observation
    mag: np.ndarray
    mag_err: np.ndarray
    logp: np.ndarray      # per star
    ebv: np.ndarray       # per star
    R: np.ndarray         # per band
    bands: list[str]
    ebv_err: np.ndarray | None = None   # per star; used when E(B-V) is marginalised (``free_ebv``)


def make_mldata(stars: pd.DataFrame, obs: pd.DataFrame, bands: list[str], rv: float = 3.1,
                keep: np.ndarray | None = None) -> MLData:
    """Build MLData from the PLData-style tables (stars has period_h, ebv; obs has star, band, mag, mag_err).

    ``keep`` is a boolean mask over ``stars``; the star index is remapped, so the parallaxes passed to
    ``fit_ml``/``negloglike`` must be masked the same way (``plxc[keep]``, ``sig[keep]``). A length mismatch raises.
    """
    n = len(stars)
    keep = np.ones(n, bool) if keep is None else np.asarray(keep, bool)
    remap = np.full(n, -1)
    remap[keep] = np.arange(keep.sum())
    o = obs[keep[obs.star.to_numpy()]]
    bmap = {b: k for k, b in enumerate(bands)}
    s = stars[keep]
    ee = s.ebv_err.to_numpy(float) if "ebv_err" in s else None
    return MLData(remap[o.star.to_numpy()], o.band.map(bmap).to_numpy(), o.mag.to_numpy(float),
                  o.mag_err.to_numpy(float), np.log10(s.period_h.to_numpy(float) / P0_HOURS),
                  s.ebv.to_numpy(float), ext_coeff(bands, rv), list(bands), ee)


def sigma_eff(sig, k=1.0, floor=0.0):
    """Inflated parallax error: sqrt((k sigma)^2 + floor^2)."""
    return np.sqrt((k * np.asarray(sig, float)) ** 2 + floor**2)


def check_star_arrays(d: MLData, plxc, sig) -> None:
    """Raise if the parallax arrays do not have one entry per (retained) star of ``d``."""
    n = len(d.logp)
    if len(plxc) != n or len(sig) != n:
        raise ValueError(f"parallax arrays have {len(plxc)}/{len(sig)} entries for {n} stars in MLData; "
                         "apply make_mldata's keep mask to plxc and sig too")


def negloglike(theta, d: MLData, plxc, sig, inflate: bool = True, kfun=None, free_ebv: bool = False):
    """-log L. theta = [M0 (nb), alpha (nb), log s (nb)] + [log k, log f] if ``inflate``.

    ``plxc`` is the corrected parallax (mas) and ``sig`` its formal error. ``kfun(theta_tail, plxc, sig)``
    may override the error model (returns sigma_eff per star). ``free_ebv`` also marginalises each star's
    E(B-V) over a Gaussian prior N(d.ebv, d.ebv_err^2). The PyMC model truncates that prior at zero; this
    Gaussian marginal ignores the truncation (and the PyMC priors on the band parameters and bounds on mu).
    """
    check_star_arrays(d, plxc, sig)
    nb = len(d.bands)
    M0, alpha, s = theta[:nb], theta[nb:2 * nb], np.exp(theta[2 * nb:3 * nb])
    tail = theta[3 * nb:]
    if kfun is not None:
        se = kfun(tail, plxc, sig)
    elif inflate:
        se = sigma_eff(sig, np.exp(tail[0]), np.exp(tail[1]))
    else:
        se = np.asarray(sig, float)
    ns = len(plxc)
    mu0 = 10.0 - 5.0 * np.log10(plxc)
    smu2 = (LN10_5 * se / plxc) ** 2
    r = (d.mag - M0[d.band] - alpha[d.band] * d.logp[d.star] - d.ebv[d.star] * d.R[d.band]) - mu0[d.star]
    v = d.mag_err**2 + s[d.band] ** 2
    w = 1.0 / v
    Sw = np.bincount(d.star, w, ns)
    Swr = np.bincount(d.star, w * r, ns)
    Swr2 = np.bincount(d.star, w * r * r, ns)
    logv = 0.5 * np.bincount(d.star, np.log(v), ns)
    if free_ebv:
        if d.ebv_err is None:
            raise ValueError("free_ebv needs MLData.ebv_err (an ebv_err column in make_mldata's stars)")
        # y_i = dmu_i + R_j dE_i + eps: marginalise (dmu, dE) ~ N(0, diag(smu2, se2)) by Woodbury (2x2 per star)
        se2 = np.maximum(d.ebv_err, 1e-4) ** 2
        R = d.R[d.band]
        a11 = Sw + 1.0 / smu2
        a12 = np.bincount(d.star, w * R, ns)
        a22 = np.bincount(d.star, w * R * R, ns) + 1.0 / se2
        b2 = np.bincount(d.star, w * R * r, ns)
        det = a11 * a22 - a12**2
        quad = (a22 * Swr**2 - 2 * a12 * Swr * b2 + a11 * b2**2) / det
        nll = 0.5 * (Swr2 - quad) + logv + 0.5 * np.log(smu2) + 0.5 * np.log(se2) + 0.5 * np.log(det)
        return float(nll.sum())
    A = Sw + 1.0 / smu2
    nll = 0.5 * (Swr2 - Swr**2 / A) + logv + 0.5 * np.log(smu2) + 0.5 * np.log(A)
    return float(nll.sum())


def fit_ml(d: MLData, plxc, sig, inflate: bool = True, kfun=None, tail0=(0.0, -6.0), x0=None, fix_tail=None,
           tail_bounds=None, tail_names=None, free_ebv: bool = False):
    """Maximise the likelihood. Returns dict with M0, alpha, s (arrays), k, f_uas, nll, theta, n_star, success.

    ``fix_tail`` (array) fixes the error-model parameters (log k, log f) instead of fitting them.
    The default bounds on (log k, log f) and the k / f_uas outputs apply only to the built-in error model
    (``kfun`` None). ``free_ebv`` marginalises E(B-V) as in ``negloglike``. A custom ``kfun`` takes ``tail_bounds`` (one (lo, hi) per tail parameter; unbounded if
    omitted) and ``tail_names`` (default tail0, tail1, ...), and its fitted tail is returned as out["tail"].
    """
    check_star_arrays(d, plxc, sig)
    nb = len(d.bands)
    if x0 is None:
        x0 = np.concatenate([np.full(nb, 1.0), np.full(nb, -3.2), np.full(nb, np.log(0.15))])
    tail0 = np.asarray(tail0, float) if (inflate or kfun is not None) else np.zeros(0)
    builtin = kfun is None and inflate
    n_tail = len(tail0) if fix_tail is None else len(fix_tail)
    if tail_bounds is None:
        tail_bounds = [(-6, 4), (-12, -2)] if builtin else [(None, None)] * n_tail
    if fix_tail is None and len(tail_bounds) != n_tail:
        raise ValueError(f"tail_bounds has {len(tail_bounds)} entries for {n_tail} tail parameters")
    if tail_names is not None and len(tail_names) != n_tail:
        raise ValueError(f"tail_names has {len(tail_names)} entries for {n_tail} tail parameters")
    if tail_names is not None and len(set(tail_names)) != len(tail_names):
        raise ValueError(f"tail_names must be distinct, got {list(tail_names)}")
    if fix_tail is not None:
        fixed = np.asarray(fix_tail, float)
        res = minimize(lambda x: negloglike(np.concatenate([x, fixed]), d, plxc, sig, inflate, kfun, free_ebv), x0,
                       method="L-BFGS-B")
        theta = np.concatenate([res.x, fixed])
    else:
        x = np.concatenate([x0, tail0])
        bounds = [(None, None)] * (3 * nb) + list(tail_bounds)
        res = minimize(lambda x: negloglike(x, d, plxc, sig, inflate, kfun, free_ebv), x, method="L-BFGS-B",
                       bounds=bounds)
        theta = res.x
    out = {"M0": theta[:nb], "alpha": theta[nb:2 * nb], "s": np.exp(theta[2 * nb:3 * nb]), "nll": res.fun,
           "theta": theta, "n_star": int(len(plxc)), "success": bool(res.success), "bands": d.bands}
    tail = theta[3 * nb:]
    if builtin:
        out["k"], out["f_uas"] = float(np.exp(tail[0])), float(1e3 * np.exp(tail[1]))
    elif len(tail):
        out["tail"] = dict(zip(tail_names or [f"tail{i}" for i in range(len(tail))], map(float, tail)))
    return out


def profile_k(d: MLData, plxc, sig, ks, floor_uas: float = 0.0):
    """Profile over fixed inflation k (floor fixed): returns DataFrame k, nll, mean s, M0 (Ks if present)."""
    rows = []
    x0 = None
    for k in ks:
        f = fit_ml(d, plxc, sig, inflate=True, fix_tail=[np.log(k), np.log(max(floor_uas, 1e-6) * 1e-3)], x0=x0)
        x0 = f["theta"][:3 * len(d.bands)]
        rows.append({"k": k, "nll": f["nll"], "s_mean": float(f["s"].mean()),
                     **{"s_" + b: float(f["s"][j]) for j, b in enumerate(d.bands)},
                     **{"M0_" + b: float(f["M0"][j]) for j, b in enumerate(d.bands)}})
    return pd.DataFrame(rows)
