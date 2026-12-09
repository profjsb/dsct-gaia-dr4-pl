"""Experiment 5b (Exact parallax-space ML, bootstraps, simulations, spatial CV, and forecasts).

    uv run python p2_dsct_pl_relations/scripts/exp5_review2.py [B]
Writes results/exp5_review2.json. Requires results/exp5_mcmc.json (from scripts/exp5_mcmc.py) and
cached Parquet / CSV inputs only.

Core methodological upgrade:
  exact_plx_nll_and_grad() integrates out each star's distance modulus mu_i over the EXACT nonlinear
  parallax likelihood N(plx_i - b_i | 10^((10 - mu_i)/5) + dplx, sigma_eff_i^2) via 25-point
  Gauss-Hermite quadrature (with exact analytical gradients via the Fisher/EM identity), reproducing
  the primary PyMC zero points and DR4-DR3 differences to <= 0.0003 mag across all 11 bands (~0.15 s/fit).

Blocks of results/exp5_review2.json (mapping to Valency Review 2 Changes 1-12):
  lsst_saturation      LSST single-visit saturation distances across period and extinction distributions (Change 1).
  exact_paired         ExactML vs PyMC comparison, draw-by-draw validation against the 50 direct PyMC
                       HEALPix-block draws, 300-draw paired bootstraps (star, hpx4, hpx8), and synthetic
                       interval-coverage validation (Change 2).
  paired_error_models  300-draw paired bootstraps (star, hpx4, hpx8) under 15 uas floor, common-mode tau,
                       and tau + 15 uas floor across all 11 bands (Change 10).
  free_dplx            Paired block bootstrap of free-dplx fits (baseline flat-mu and hierarchical Normal-mu +
                       common-mode tau) plus multi-seed offset-recovery simulations (Change 5).
  spatial_cv           5-fold spatially separated (HEALPix Nside=4) held-out photometric inversion across
                       all-11, optical+NIR, and optical-only band sets; comparison to Bayestar19 DR4,
                       independent Edenhofer+2024, and high-S/N DR4 parallaxes with reference-error
                       deconvolution, coverage, and distance-reddening error covariance (Changes 3, 12).
  predictive_halo      Held-out red-optical (r-y) distance recovery & common-mode predictive coverage,
                       held-out low-metallicity evaluation under LAMOST & XP P-L-Z calibrations, and
                       50 kpc Rubin/LSST forward-noise statistical vs systematic error budget (Changes 4, 11).
  far_disk             Forward-modeled 10 kpc heavily reddened far-disk inversion (LSST optical-only vs
                       optical+NIR, with R_V variation and depth limits) (Change 12).
  dust_harmonized      Dust-map comparisons recomputed on the 0.884-harmonized Bayestar19 scale (Change 7).
  feh_boot             HEALPix Nside=4 spatial-block bootstraps of P-L-Z beta_j under baseline and
                       common-mode tau models for LAMOST and XP (Change 9).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr

SCRIPTS = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import model  # noqa: E402
from exp4_review import block_draw, healpix_groups, ml_inputs, resample_mldata  # noqa: E402
from exp5_mcmc import (  # noqa: E402
    B19_TO_EBV,
    BANDS,
    FEH_HI,
    FEH_LO,
    FEH_PIVOT,
    IR_BANDS,
    OPT_RED,
    SEED,
    make_hpx_draws,
    make_spatial_folds,
)
from exp_common import build_full  # noqa: E402
from ml_fit import LN10_5, MLData  # noqa: E402
from p2common import INPUTS, RESULTS, norm_name  # noqa: E402
from p2exp import robust_sd  # noqa: E402

GH_X, GH_W = hermgauss(25)
GH_LOGW = np.log(GH_W) - 0.5 * np.log(np.pi)
SQRT2 = np.sqrt(2.0)
LOG_2PI_HALF = 0.5 * np.log(2.0 * np.pi)
LSST_SAT_R = 16.0
LSST_DEPTH_R = 24.5
LSST_DEPTH_G = 25.0
STREAM_D_KPC = 50.0
EQUIV = 0.01


# ---------------------------------------------------------------- Exact nonlinear parallax-space ML

def exact_plx_nll_and_grad(
    theta: np.ndarray,
    md: MLData,
    plxc: np.ndarray,
    sig: np.ndarray,
    *,
    floor_mas: float = 0.0,
    fit_tau: bool = False,
    fit_dplx: bool = False,
    pop_mu: bool = False,
    fit_feh: bool = False,
    feh: np.ndarray | None = None,
    dplx_prior_mas: float | None = 0.03,
) -> tuple[float, np.ndarray]:
    """Negative marginal log-likelihood and exact analytical gradient for the multiband P-L model.

    Analytically marginalizes E(B-V)_i (Gaussian prior) and optional star-level common-mode c_i ~ N(0, tau^2),
    and integrates out mu_i over the exact nonlinear parallax likelihood via 25-point Gauss-Hermite quadrature.
    """
    nb = len(md.bands)
    M0 = theta[:nb]
    alpha = theta[nb:2 * nb]
    log_s = theta[2 * nb:3 * nb]
    s_b = np.exp(log_s)
    idx = 3 * nb
    beta = None
    if fit_feh:
        beta = theta[idx:idx + nb]
        idx += nb
    tau2 = 0.0
    if fit_tau:
        tau2 = float(np.exp(2.0 * theta[idx]))
        idx += 1
    dplx = 0.0
    if fit_dplx:
        dplx = float(theta[idx])
        idx += 1
    mu_pop = 0.0
    sd_pop = 1.0
    log_sd_pop = 0.0
    if pop_mu:
        mu_pop = float(theta[idx])
        log_sd_pop = float(theta[idx + 1])
        sd_pop = float(np.exp(log_sd_pop))
        idx += 2

    ns = len(plxc)
    se = np.sqrt(sig**2 + floor_mas**2)
    se_inv2 = 1.0 / (se**2)

    st = md.star
    bd = md.band
    r0 = md.mag - M0[bd] - alpha[bd] * md.logp[st] - md.ebv[st] * md.R[bd]
    if fit_feh:
        r0 = r0 - beta[bd] * feh[st]
    s2_obs = s_b[bd] ** 2
    v = md.mag_err**2 + s2_obs
    w = 1.0 / v
    R = md.R[bd]

    Sw = np.bincount(st, w, ns)
    Swr = np.bincount(st, w * r0, ns)
    Swr2 = np.bincount(st, w * r0 * r0, ns)
    SwR = np.bincount(st, w * R, ns)
    SwR2 = np.bincount(st, w * R * R, ns)
    SwRr = np.bincount(st, w * R * r0, ns)
    logv = 0.5 * np.bincount(st, np.log(v), ns)

    se2 = np.maximum(md.ebv_err, 1e-4) ** 2
    B2 = SwR2 + 1.0 / se2
    P = Sw - (SwR**2) / B2
    L = Swr - SwR * SwRr / B2
    mu_phot = L / P
    v_phot = 1.0 / P + tau2
    h = 1.0 / v_phot

    # Proposal for Gauss-Hermite centering around Laplace mode
    plx_pos = np.clip(plxc - dplx, 0.05, None)
    mu_plx0 = 10.0 - 5.0 * np.log10(plx_pos)
    v_plx0 = (LN10_5 * se / plx_pos) ** 2
    prec_q = h + 1.0 / v_plx0 + (1.0 / (sd_pop**2) if pop_mu else 0.0)
    v_q = 1.0 / prec_q
    sd_q = np.sqrt(v_q)
    mu_q = (mu_phot * h + mu_plx0 / v_plx0 + (mu_pop / (sd_pop**2) if pop_mu else 0.0)) * v_q

    mu_grid = mu_q[:, None] + SQRT2 * sd_q[:, None] * GH_X[None, :]
    plx_mod = 10.0 ** ((10.0 - mu_grid) / 5.0) + dplx
    log_p_plx = -0.5 * ((plxc[:, None] - plx_mod) ** 2) * se_inv2[:, None] - np.log(se[:, None])
    log_p_phot = -0.5 * ((mu_grid - mu_phot[:, None]) ** 2) * h[:, None]
    log_p_pop = (-0.5 * ((mu_grid - mu_pop) / sd_pop) ** 2 - log_sd_pop) if pop_mu else 0.0

    log_f = log_p_plx + log_p_phot + log_p_pop + GH_X[None, :] ** 2 + GH_LOGW[None, :]
    lse = logsumexp(log_f, axis=1)
    log_int = lse + LOG_2PI_HALF + np.log(sd_q)
    const = (
        0.5 * (Swr2 - (SwRr**2) / B2 - (L**2) / P)
        + logv
        + 0.5 * np.log(se2 * B2)
        + 0.5 * np.log(1.0 + tau2 * P)
    )
    nll = float((const - log_int).sum())
    if fit_dplx and dplx_prior_mas is not None:
        nll += 0.5 * (dplx / dplx_prior_mas) ** 2

    # Posterior weights over mu_grid (Fisher/EM gradient identity)
    W = np.exp(log_f - lse[:, None])
    mu_bar = (W * mu_grid).sum(axis=1)
    mu_var = (W * (mu_grid - mu_bar[:, None]) ** 2).sum(axis=1)

    D_mu = mu_bar - mu_phot
    E_dmu2 = D_mu**2 + mu_var
    denom = 1.0 + tau2 * P

    dL = -(mu_phot + h * D_mu / P)
    dP = 0.5 * (mu_phot**2) + 0.5 * tau2 / denom + 0.5 * E_dmu2 / (denom**2) + h * D_mu * (mu_phot / P)
    dB2 = 0.5 * (SwRr / B2) ** 2 + 0.5 / B2 + dP * (SwR / B2) ** 2 + dL * (SwR * SwRr / (B2**2))

    g_Sw = dP
    g_Swr = dL
    g_Swr2 = 0.5
    g_SwR = -2.0 * dP * (SwR / B2) - dL * (SwRr / B2)
    g_SwR2 = dB2
    g_SwRr = -(SwRr / B2) - dL * (SwR / B2)

    g_r0 = w * (g_Swr[st] + 2.0 * r0 * g_Swr2 + R * g_SwRr[st])
    g_w = (
        g_Sw[st]
        + r0 * g_Swr[st]
        + (r0**2) * g_Swr2
        + R * g_SwR[st]
        + (R**2) * g_SwR2[st]
        + R * r0 * g_SwRr[st]
    )
    g_log_s_obs = s2_obs * w * (1.0 - 2.0 * w * g_w)

    grads = [
        np.bincount(bd, -g_r0, nb),
        np.bincount(bd, -g_r0 * md.logp[st], nb),
        np.bincount(bd, g_log_s_obs, nb),
    ]
    if fit_feh:
        grads.append(np.bincount(bd, -g_r0 * feh[st], nb))
    if fit_tau:
        grads.append(np.array([float((tau2 * h * (1.0 - h * E_dmu2)).sum())]))
    if fit_dplx:
        g_dplx = float((-((plxc[:, None] - plx_mod) * W).sum(axis=1) * se_inv2).sum())
        if dplx_prior_mas is not None:
            g_dplx += dplx / (dplx_prior_mas**2)
        grads.append(np.array([g_dplx]))
    if pop_mu:
        g_mu_pop = float(((mu_pop - mu_bar) / (sd_pop**2)).sum())
        g_log_sd_pop = float(ns - (((mu_bar - mu_pop) ** 2 + mu_var) / (sd_pop**2)).sum())
        grads.append(np.array([g_mu_pop, g_log_sd_pop]))

    return nll, np.concatenate(grads)


def fit_exact_plx(
    md: MLData,
    plxc: np.ndarray,
    sig: np.ndarray,
    *,
    floor_mas: float = 0.0,
    fit_tau: bool = False,
    fit_dplx: bool = False,
    pop_mu: bool = False,
    fit_feh: bool = False,
    feh: np.ndarray | None = None,
    dplx_prior_mas: float | None = 0.03,
    x0: np.ndarray | None = None,
    tries: int = 3,
) -> dict:
    """Maximize the exact nonlinear parallax-space marginal likelihood using L-BFGS-B."""
    nb = len(md.bands)
    if x0 is None:
        parts = [np.full(nb, 1.2), np.full(nb, -3.2), np.full(nb, np.log(0.15 if not fit_tau else 0.07))]
        if fit_feh:
            parts.append(np.full(nb, -0.1))
        if fit_tau:
            parts.append(np.array([np.log(0.22)]))
        if fit_dplx:
            parts.append(np.array([0.0]))
        if pop_mu:
            parts.append(np.array([10.6, np.log(1.0)]))
        x0 = np.concatenate(parts)

    bounds = [(None, None)] * (2 * nb) + [(-8.0, 2.0)] * nb
    if fit_feh:
        bounds += [(-5.0, 5.0)] * nb
    if fit_tau:
        bounds.append((-9.0, 1.0))
    if fit_dplx:
        bounds.append((-0.25, 0.25))
    if pop_mu:
        bounds += [(5.0, 15.0), (-3.0, 2.0)]

    kw = dict(
        floor_mas=floor_mas, fit_tau=fit_tau, fit_dplx=fit_dplx,
        pop_mu=pop_mu, fit_feh=fit_feh, feh=feh, dplx_prior_mas=dplx_prior_mas,
    )
    th = np.asarray(x0, float).copy()
    res = None
    for _ in range(tries):
        res = minimize(
            lambda x: exact_plx_nll_and_grad(x, md, plxc, sig, **kw),
            th, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 500},
        )
        th = res.x
        if res.success and np.isfinite(res.fun) and np.all(np.isfinite(th)):
            break

    out = {
        "M0": th[:nb], "alpha": th[nb:2 * nb], "s": np.exp(th[2 * nb:3 * nb]),
        "nll": float(res.fun), "theta": th, "success": bool(res.success), "bands": list(md.bands),
    }
    i = 3 * nb
    if fit_feh:
        out["beta"] = th[i:i + nb]
        i += nb
    if fit_tau:
        out["tau"] = float(np.exp(th[i]))
        i += 1
    if fit_dplx:
        out["dplx_uas"] = float(1e3 * th[i])
        i += 1
    if pop_mu:
        out["mu_pop"] = float(th[i])
        out["sd_pop"] = float(np.exp(th[i + 1]))
    return out


def fit_ok(f: dict) -> bool:
    return bool(f["success"]) and np.isfinite(f["nll"]) and np.all(np.isfinite(f["theta"]))


# ---------------------------------------------------------------- Worker pools for fast parallel bootstraps

_W: dict = {}


def _init_w(md, plx, x0_3, x0_4, kw):
    _W.clear()
    _W.update(md=md, plx=plx, x0_3=x0_3, x0_4=x0_4, kw=kw)


def _boot_paired_one(idx):
    md = resample_mldata(_W["md"], idx)
    p3 = (_W["plx"]["DR3"][0][idx], _W["plx"]["DR3"][1][idx])
    p4 = (_W["plx"]["DR4"][0][idx], _W["plx"]["DR4"][1][idx])
    kw = _W["kw"]
    f3 = fit_exact_plx(md, *p3, x0=_W["x0_3"], **kw)
    f4 = fit_exact_plx(md, *p4, x0=_W["x0_4"], **kw)
    nb = len(md.bands)
    extra = 2 if kw.get("fit_dplx") else 0
    if not (fit_ok(f3) and fit_ok(f4)):
        return np.full(5 * nb + extra, np.nan)
    parts = [f4["M0"] - f3["M0"], f4["alpha"] - f3["alpha"], f4["s"] - f3["s"], f3["M0"], f4["M0"]]
    if extra:
        parts.append(np.array([f3["dplx_uas"], f4["dplx_uas"]]))
    return np.concatenate(parts)


def run_paired_exact_boot(md, plx, draws, kw, workers=10):
    f3 = fit_exact_plx(md, *plx["DR3"], **kw)
    f4 = fit_exact_plx(md, *plx["DR4"], **kw)
    if not (fit_ok(f3) and fit_ok(f4)):
        raise RuntimeError(f"full-sample ExactML fit failed for kw={kw}")
    with ProcessPoolExecutor(workers, initializer=_init_w, initargs=(md, plx, f3["theta"], f4["theta"], kw)) as ex:
        mat = np.array(list(ex.map(_boot_paired_one, draws, chunksize=4)))
    return f3, f4, mat


def summarize_paired_exact(f3, f4, mat, bands):
    nb = len(bands)
    ok = np.all(np.isfinite(mat), axis=1)
    mat = mat[ok]
    if len(mat) < 2:
        raise RuntimeError(f"fewer than 2 valid draws ({len(mat)})")
    pt_dM0 = f4["M0"] - f3["M0"]
    pt_dalpha = f4["alpha"] - f3["alpha"]
    pt_ds = f4["s"] - f3["s"]
    out = {"n_valid": int(len(mat)), "by_band": {}}
    for j, b in enumerate(bands):
        r = {}
        for name, pt, col in (("dM0", pt_dM0[j], j), ("dalpha", pt_dalpha[j], nb + j), ("ds", pt_ds[j], 2 * nb + j)):
            dev = mat[:, col] - pt
            r[name] = float(pt)
            r[name + "_sd"] = float(dev.std(ddof=1))
            for q in (2.5, 5, 95, 97.5):
                r[f"{name}_dev{q:g}"] = float(np.percentile(dev, q))
        r["M0_dr3_sd"] = float(mat[:, 3 * nb + j].std(ddof=1))
        r["M0_dr4_sd"] = float(mat[:, 4 * nb + j].std(ddof=1))
        out["by_band"][b] = r
    up = lambda x: float(np.ceil(x * 1000.0 - 1e-9) / 1000.0)
    for tag, bl in (("ir", IR_BANDS), ("all", bands)):
        out[f"margin_{tag}_90"] = up(
            max(max(abs(out["by_band"][b]["dM0"] + out["by_band"][b]["dM0_dev5"]),
                    abs(out["by_band"][b]["dM0"] + out["by_band"][b]["dM0_dev95"])) for b in bl)
        )
    out["n_equiv_001"] = int(sum(
        -EQUIV < out["by_band"][b]["dM0"] + out["by_band"][b]["dM0_dev5"]
        and out["by_band"][b]["dM0"] + out["by_band"][b]["dM0_dev95"] < EQUIV
        for b in bands
    ))
    if mat.shape[1] >= 5 * nb + 2:
        d3, d4 = mat[:, 5 * nb], mat[:, 5 * nb + 1]
        dd = d4 - d3
        pt3, pt4 = f3["dplx_uas"], f4["dplx_uas"]
        pt_dd = pt4 - pt3
        out["dplx"] = {
            "dr3": float(pt3), "dr3_sd": float(d3.std(ddof=1)),
            "dr4": float(pt4), "dr4_sd": float(d4.std(ddof=1)),
            "diff": float(pt_dd), "diff_sd": float(dd.std(ddof=1)),
            "diff_lo95": float(pt_dd + np.percentile(dd - pt_dd, 2.5)),
            "diff_hi95": float(pt_dd + np.percentile(dd - pt_dd, 97.5)),
        }
    return out


# ---------------------------------------------------------------- Block 1: LSST saturation (Change 1)

def compute_lsst_saturation(st: pd.DataFrame, m0_csv: pd.DataFrame) -> dict:
    r_row = m0_csv[(m0_csv.case == "DR4 bias") & (m0_csv.band == "r")].iloc[0]
    M0_r, alpha_r = float(r_row["M0"]), float(r_row["alpha"])
    R_r = float(model.ext_coeff(["r"], 3.1)[0])

    def d_sat_kpc(period_h, ebv):
        M_r = M0_r + alpha_r * np.log10(np.asarray(period_h, float) / model.P0_HOURS)
        mu_sat = LSST_SAT_R - M_r - R_r * np.asarray(ebv, float)
        return 10.0 ** ((mu_sat + 5.0) / 5.0) / 1e3

    per = st["period_h"].to_numpy(float)
    ebv = st["ebv"].to_numpy(float)
    r_1kpc = M0_r + 10.0  # mu(1 kpc) = 10.0, E(B-V) = 0

    # Observed PS1 r magnitudes in Table A.1 for the fit stars
    a1 = pd.read_csv(INPUTS / "guo2025_tablea1.csv")
    a1["name_norm"] = a1["Name"].map(norm_name)
    m = st[["name"]].merge(a1[["name_norm", "rmag"]], left_on="name", right_on="name_norm", how="left")
    rmag = m["rmag"].dropna().to_numpy(float)

    d_star = d_sat_kpc(per, ebv)
    return {
        "r_sat": LSST_SAT_R,
        "M0_r": M0_r,
        "alpha_r": alpha_r,
        "R_r": R_r,
        "r_at_1kpc_P0_E0": float(r_1kpc),
        "d_sat_kpc_P0_E0": float(d_sat_kpc(model.P0_HOURS, 0.0)),
        "by_period_E0": {
            "P_min_h": float(per.min()), "d_sat_Pmin_kpc": float(d_sat_kpc(per.min(), 0.0)),
            "P_p05_h": float(np.percentile(per, 5)), "d_sat_Pp05_kpc": float(d_sat_kpc(np.percentile(per, 5), 0.0)),
            "P_p50_h": float(np.median(per)), "d_sat_Pp50_kpc": float(d_sat_kpc(np.median(per), 0.0)),
            "P_p95_h": float(np.percentile(per, 95)), "d_sat_Pp95_kpc": float(d_sat_kpc(np.percentile(per, 95), 0.0)),
            "P_max_h": float(per.max()), "d_sat_Pmax_kpc": float(d_sat_kpc(per.max(), 0.0)),
        },
        "by_ebv_P0": {
            "ebv_med": float(np.median(ebv)), "d_sat_ebv_med_kpc": float(d_sat_kpc(model.P0_HOURS, np.median(ebv))),
            "ebv_p95": float(np.percentile(ebv, 95)), "d_sat_ebv_p95_kpc": float(d_sat_kpc(model.P0_HOURS, np.percentile(ebv, 95))),
            "ebv_1p0": 1.0, "d_sat_ebv_1p0_kpc": float(d_sat_kpc(model.P0_HOURS, 1.0)),
        },
        "sample_rmag": {
            "n_with_r": int(len(rmag)),
            "n_sat_lt16": int((rmag < LSST_SAT_R).sum()),
            "n_unsat_ge16": int((rmag >= LSST_SAT_R).sum()),
            "pct_sat_lt16": float(100.0 * np.mean(rmag < LSST_SAT_R)),
            "r_p05": float(np.percentile(rmag, 5)),
            "r_med": float(np.median(rmag)),
            "r_p95": float(np.percentile(rmag, 95)),
            "r_max": float(rmag.max()),
            "d_sat_star_p05_kpc": float(np.percentile(d_star, 5)),
            "d_sat_star_med_kpc": float(np.median(d_star)),
            "d_sat_star_p95_kpc": float(np.percentile(d_star, 95)),
        },
    }


# ---------------------------------------------------------------- Block 2b: Coverage simulation (Change 2)

def _cov_sim_one(args):
    sim_i, md, st_ra, st_dec, plx_true, e3, e4, M0_t, alpha_t, s_t, mode, B_in, seed = args
    rng = np.random.default_rng(seed + 1000 * sim_i)
    ns = len(plx_true)
    mu_true = 10.0 - 5.0 * np.log10(plx_true)
    g4 = healpix_groups(st_ra, st_dec, 4)
    u, inv = np.unique(g4, return_inverse=True)
    pix_off3 = rng.normal(0.0, 0.005, len(u))[inv]
    pix_off4 = rng.normal(0.0, 0.005, len(u))[inv]
    z4 = rng.normal(0.0, e4)
    if mode == "matched_spatial":
        # Matched model: independent-band scatter + nested formal errors + 5 uas HEALPix-4 correlated offsets
        extra_var = np.maximum(e3**2 - e4**2, 0.0)
        z3 = z4 + rng.normal(0.0, np.sqrt(extra_var))
        c_star = np.zeros(ns)
        s_obs = s_t
    else:
        # Misspecified model: common-mode tau=0.22 + 15 uas shared excess + 5 uas HEALPix-4 offsets
        z4 = z4 + rng.normal(0.0, 0.015, ns)
        extra_var = np.maximum(e3**2 - e4**2, 0.0)
        z3 = z4 + rng.normal(0.0, np.sqrt(extra_var))
        c_star = rng.normal(0.0, 0.22, ns)
        s_obs = np.full(len(md.bands), 0.06)
    p3 = np.clip(plx_true + z3 + pix_off3, 0.05, None)
    p4 = np.clip(plx_true + z4 + pix_off4, 0.05, None)

    e_true = np.clip(md.ebv + rng.normal(0.0, md.ebv_err), 0.0, None)
    mag_sim = (
        mu_true[md.star] + M0_t[md.band] + alpha_t[md.band] * md.logp[md.star]
        + e_true[md.star] * md.R[md.band] + c_star[md.star]
        + rng.normal(0.0, np.hypot(md.mag_err, s_obs[md.band]))
    )
    md_s = MLData(md.star, md.band, mag_sim, md.mag_err, md.logp, md.ebv, md.R, md.bands, md.ebv_err)
    f3 = fit_exact_plx(md_s, p3, e3)
    f4 = fit_exact_plx(md_s, p4, e4)
    if not (fit_ok(f3) and fit_ok(f4)):
        return None
    pt = f4["M0"] - f3["M0"]
    b_dM0 = []
    for _ in range(B_in):
        idx = block_draw(g4, rng)
        mdi = resample_mldata(md_s, idx)
        g3 = fit_exact_plx(mdi, p3[idx], e3[idx], x0=f3["theta"])
        g4_ = fit_exact_plx(mdi, p4[idx], e4[idx], x0=f4["theta"])
        if fit_ok(g3) and fit_ok(g4_):
            b_dM0.append(g4_["M0"] - g3["M0"])
    if len(b_dM0) < 20:
        return None
    b_dM0 = np.array(b_dM0)
    dev = b_dM0 - pt[None, :]
    lo90 = pt + np.percentile(dev, 5.0, axis=0)
    hi90 = pt + np.percentile(dev, 95.0, axis=0)
    lo95 = pt + np.percentile(dev, 2.5, axis=0)
    hi95 = pt + np.percentile(dev, 97.5, axis=0)
    sd = b_dM0.std(axis=0, ddof=1)
    return pt, lo90, hi90, lo95, hi95, sd


def run_paired_coverage_sim(md, st, plx, f4_pt, n_sim=80, B_in=80, workers=10):
    out = {}
    jks = BANDS.index("Ks")
    ir_idx = [BANDS.index(b) for b in IR_BANDS]
    for m_idx, (mode, ns_, bi_) in enumerate((("matched_spatial", n_sim, B_in), ("misspec_tau_f15", 60, 60))):
        args = [
            (i, md, st.ra.to_numpy(), st.dec.to_numpy(), plx["DR4"][0].copy(), plx["DR3"][1].copy(),
             plx["DR4"][1].copy(), f4_pt["M0"], f4_pt["alpha"], f4_pt["s"], mode, bi_, SEED + 7000 + 50000 * m_idx)
            for i in range(ns_)
        ]
        with ProcessPoolExecutor(workers) as ex:
            res = [r for r in ex.map(_cov_sim_one, args) if r is not None]
        pts = np.array([r[0] for r in res])
        lo90 = np.array([r[1] for r in res])
        hi90 = np.array([r[2] for r in res])
        lo95 = np.array([r[3] for r in res])
        hi95 = np.array([r[4] for r in res])
        sds = np.array([r[5] for r in res])
        c90 = (lo90 < 0.0) & (0.0 < hi90)
        c95 = (lo95 < 0.0) & (0.0 < hi95)
        mu_pt = pts.mean(axis=0)[None, :]
        c90_c = (lo90 < mu_pt) & (mu_pt < hi90)
        c95_c = (lo95 < mu_pt) & (mu_pt < hi95)
        out[mode] = {
            "n_sim": int(len(res)), "B_inner": int(bi_),
            "mean_bias_Ks": float(pts[:, jks].mean()),
            "emp_sd_Ks": float(pts[:, jks].std(ddof=1)),
            "mean_boot_sd_Ks": float(sds[:, jks].mean()),
            "sd_ratio_Ks": float(sds[:, jks].mean() / pts[:, jks].std(ddof=1)),
            "cov90_Ks": float(c90[:, jks].mean()), "cov95_Ks": float(c95[:, jks].mean()),
            "cov90_ir_mean": float(c90[:, ir_idx].mean()), "cov95_ir_mean": float(c95[:, ir_idx].mean()),
            "cov90_all_mean": float(c90.mean()), "cov95_all_mean": float(c95.mean()),
            "cov90_centered_Ks": float(c90_c[:, jks].mean()), "cov95_centered_Ks": float(c95_c[:, jks].mean()),
        }
    return out


# ---------------------------------------------------------------- Block 3: Offset-recovery simulations (Change 5)

def _dplx_sim_one(args):
    sim_i, md, plx_true, e3, e4, M0_t, alpha_t, s_t, scen, dplx_true_uas, seed = args
    rng = np.random.default_rng(seed + 100 * sim_i)
    ns = len(plx_true)
    mu_true = 10.0 - 5.0 * np.log10(plx_true)
    e_true = np.clip(md.ebv + rng.normal(0.0, md.ebv_err), 0.0, None)
    if scen["gen_tau"] > 0:
        c_star = rng.normal(0.0, scen["gen_tau"], ns)
        s_obs = np.full(len(md.bands), scen["gen_s"])
    else:
        c_star = np.zeros(ns)
        s_obs = s_t
    mag_sim = (
        mu_true[md.star] + M0_t[md.band] + alpha_t[md.band] * md.logp[md.star]
        + e_true[md.star] * md.R[md.band] + c_star[md.star]
        + rng.normal(0.0, np.hypot(md.mag_err, s_obs[md.band]))
    )
    md_s = MLData(md.star, md.band, mag_sim, md.mag_err, md.logp, md.ebv, md.R, md.bands, md.ebv_err)
    fl = scen["gen_floor_mas"]
    dplx_mas = dplx_true_uas * 1e-3
    p3 = np.clip(plx_true + dplx_mas + rng.normal(0.0, np.hypot(e3, fl)), 0.05, None)
    p4 = np.clip(plx_true + dplx_mas + rng.normal(0.0, np.hypot(e4, fl)), 0.05, None)
    fkw = dict(fit_dplx=True, fit_tau=scen["fit_tau"], pop_mu=scen["pop_mu"],
               floor_mas=scen["fit_floor_mas"], dplx_prior_mas=0.03)
    f3 = fit_exact_plx(md_s, p3, e3, **fkw)
    f4 = fit_exact_plx(md_s, p4, e4, **fkw)
    if not (fit_ok(f3) and fit_ok(f4)):
        return None
    jks = BANDS.index("Ks")
    return (f3["dplx_uas"], f4["dplx_uas"], float(f4["M0"][jks] - f3["M0"][jks]))


def run_dplx_recovery_sims(md, plx, f4_pt, n_sim=25, workers=10):
    scenarios = {
        "indep_matched": dict(gen_tau=0.0, gen_s=0.0, gen_floor_mas=0.0, fit_tau=False, pop_mu=False, fit_floor_mas=0.0),
        "tau_to_indep": dict(gen_tau=0.25, gen_s=0.05, gen_floor_mas=0.0, fit_tau=False, pop_mu=False, fit_floor_mas=0.0),
        "tau_f15_to_indep": dict(gen_tau=0.25, gen_s=0.05, gen_floor_mas=0.015, fit_tau=False, pop_mu=False, fit_floor_mas=0.0),
        "tau_to_tau_flat": dict(gen_tau=0.25, gen_s=0.05, gen_floor_mas=0.0, fit_tau=True, pop_mu=False, fit_floor_mas=0.0),
        "tau_to_tau_pop": dict(gen_tau=0.25, gen_s=0.05, gen_floor_mas=0.0, fit_tau=True, pop_mu=True, fit_floor_mas=0.0),
        "tau_f15_to_tau_pop": dict(gen_tau=0.25, gen_s=0.05, gen_floor_mas=0.015, fit_tau=True, pop_mu=True, fit_floor_mas=0.0),
    }
    out = {}
    for s_idx, (sname, scen) in enumerate(scenarios.items()):
        out[sname] = {}
        for t_idx, dtrue in enumerate((0.0, 10.0, 25.0)):
            args = [
                (i, md, plx["DR4"][0].copy(), plx["DR3"][1].copy(), plx["DR4"][1].copy(),
                 f4_pt["M0"], f4_pt["alpha"], f4_pt["s"], scen, dtrue, SEED + 9000 + 1000 * s_idx + 100 * t_idx)
                for i in range(n_sim)
            ]
            with ProcessPoolExecutor(workers) as ex:
                rows = [r for r in ex.map(_dplx_sim_one, args) if r is not None]
            arr = np.array(rows)
            out[sname][f"true_{int(dtrue)}"] = {
                "n_valid": int(len(arr)),
                "dr3_med": float(np.median(arr[:, 0])),
                "dr3_bias": float(np.median(arr[:, 0]) - dtrue),
                "dr3_sd": float(arr[:, 0].std(ddof=1)),
                "dr4_med": float(np.median(arr[:, 1])),
                "dr4_bias": float(np.median(arr[:, 1]) - dtrue),
                "dr4_sd": float(arr[:, 1].std(ddof=1)),
                "dM0_Ks_med": float(np.median(arr[:, 2])),
                "dM0_Ks_sd": float(arr[:, 2].std(ddof=1)),
            }
    return out


# ---------------------------------------------------------------- Block 4-6: Spatial CV, Halo & Far-Disk (Changes 3, 4, 11, 12)

def invert_gls(
    a1_sub: pd.DataFrame,
    coef: dict,
    bands_use: list[str],
    *,
    tau: float = 0.0,
    rv: float = 3.1,
    min_bands: int = 4,
    min_lever: float = 1.0,
    extra_mag_noise: np.ndarray | None = None,
    mag_override: np.ndarray | None = None,
    err_override: np.ndarray | None = None,
) -> pd.DataFrame:
    """Two-parameter GLS photometric inversion (mu_hat, ebv_hat) with common-mode covariance tau^2 1 1^T."""
    cbands = coef["bands"]
    idx = [cbands.index(b) for b in bands_use]
    M0 = np.array([coef["M0"][j] for j in idx], float)
    alpha = np.array([coef["alpha"][j] for j in idx], float)
    s_b = np.array([coef["sigma_int"][j] for j in idx], float)
    R = model.ext_coeff(bands_use, rv)

    logp = np.log10(a1_sub["Per"].to_numpy(float) / model.P0_HOURS)
    m = a1_sub[[f"{b}mag" for b in bands_use]].to_numpy(float) if mag_override is None else mag_override
    e = a1_sub[[f"e_{b}mag" for b in bands_use]].to_numpy(float) if err_override is None else err_override
    if extra_mag_noise is not None:
        e = np.hypot(e, extra_mag_noise)

    y = m - M0[None, :] - np.outer(logp, alpha)
    ok = np.isfinite(y) & np.isfinite(e)
    w = np.where(ok, 1.0 / (np.where(ok, e, 0.0) ** 2 + s_b[None, :] ** 2), 0.0)
    y = np.where(ok, y, 0.0)
    s0 = w.sum(1)
    s1 = (w * R[None, :]).sum(1)
    s2 = (w * (R[None, :] ** 2)).sum(1)
    t0 = (w * y).sum(1)
    t1 = (w * R[None, :] * y).sum(1)
    lever = np.where(ok, R[None, :], -np.inf).max(1) - np.where(ok, R[None, :], np.inf).min(1)
    good = (ok.sum(1) >= min_bands) & (lever >= min_lever)

    with np.errstate(invalid="ignore", divide="ignore"):
        det = s0 * s2 - s1 * s1
        mu_hat = (s2 * t0 - s1 * t1) / det
        ebv_hat = (s0 * t1 - s1 * t0) / det
        var_mu = s2 / det + tau**2
        var_ebv = s0 / det
        cov_me = -s1 / det
        corr_me = cov_me / np.sqrt(var_mu * var_ebv)

    df = pd.DataFrame({
        "name": a1_sub["Name"].map(norm_name).to_numpy(),
        "mu_hat": mu_hat, "mu_sd": np.sqrt(var_mu),
        "ebv_hat": ebv_hat, "ebv_sd": np.sqrt(var_ebv),
        "cov_me": cov_me, "corr_me": corr_me, "n_bands": ok.sum(1),
    })
    df.loc[~good, ["mu_hat", "mu_sd", "ebv_hat", "ebv_sd", "cov_me", "corr_me"]] = np.nan
    return df


def eval_1d(diff, pred_sd, ref_sd=None) -> dict:
    diff = np.asarray(diff, float)
    pred_sd = np.asarray(pred_sd, float)
    ok = np.isfinite(diff) & np.isfinite(pred_sd) & (pred_sd > 0)
    if ref_sd is not None:
        ref_sd = np.asarray(ref_sd, float)
        ok &= np.isfinite(ref_sd) & (ref_sd >= 0)
        tot_sd = np.hypot(pred_sd[ok], ref_sd[ok])
        ref_v = ref_sd[ok]
    else:
        tot_sd = pred_sd[ok]
        ref_v = np.zeros(ok.sum())
    d = diff[ok]
    ps = pred_sd[ok]
    med = float(np.median(d))
    mad = float(1.4826 * np.median(np.abs(d - med)))
    rms = float(np.sqrt(np.mean((d - med) ** 2)))
    # Deconvolved robust scatter: subtract median reference variance in quadrature (and also exact standardized excess)
    deconv_mad = float(np.sqrt(max(mad**2 - float(np.median(ref_v**2)), 0.0)))
    deconv_rms = float(np.sqrt(max(rms**2 - float(np.mean(ref_v**2)), 0.0)))
    z_tot = np.abs(d) / tot_sd
    z_form = np.abs(d) / ps
    return {
        "n": int(len(d)),
        "median": med,
        "mad_sigma": mad,
        "rms": rms,
        "deconv_mad": deconv_mad,
        "deconv_rms": deconv_rms,
        "pred_sd_med": float(np.median(ps)),
        "ref_sd_med": float(np.median(ref_v)),
        "cov68_formal": float(np.mean(z_form <= 1.0)),
        "cov95_formal": float(np.mean(z_form <= 1.96)),
        "cov68_total": float(np.mean(z_tot <= 1.0)),
        "cov95_total": float(np.mean(z_tot <= 1.96)),
    }


def eval_cov_me(dmu, debv, corr_theory) -> dict:
    dmu, debv, ct = np.asarray(dmu, float), np.asarray(debv, float), np.asarray(corr_theory, float)
    ok = np.isfinite(dmu) & np.isfinite(debv)
    x, y = dmu[ok], debv[ok]
    # Clip extreme 1% tails for robust covariance alongside full sample
    cov = np.cov(x, y)
    r_p = float(np.corrcoef(x, y)[0, 1])
    r_s = float(spearmanr(x, y).statistic)
    return {
        "n": int(ok.sum()),
        "cov_mu_ebv": float(cov[0, 1]),
        "pearson_r": r_p,
        "spearman_rho": r_s,
        "theory_corr_med": float(np.nanmedian(ct[ok])),
    }


def compute_spatial_cv_and_halo(s_full: pd.DataFrame, both: np.ndarray, mcmc: dict) -> tuple[dict, dict, dict]:
    """Blocks 4, 5, and 6: 5-fold spatial CV inversion, predictive halo/low-Z tests, and far-disk ablation."""
    a1 = pd.read_csv(INPUTS / "guo2025_tablea1.csv")
    a1["name_norm"] = a1["Name"].map(norm_name)
    dust = pd.read_csv(RESULTS / "dust_compare.csv")
    sb = s_full[both].reset_index(drop=True).copy()
    sb["mu_dr4"] = 10.0 - 5.0 * np.log10(sb["p4c"].to_numpy(float))
    sb["mu_dr4_sd"] = LN10_5 * sb["e4"].to_numpy(float) / sb["p4c"].to_numpy(float)
    sb["poe_dr4"] = sb["p4c"].to_numpy(float) / sb["e4"].to_numpy(float)
    sb["mh_clip"] = sb["mh_gspphot"].clip(FEH_LO, FEH_HI)

    # Align a1 and dust rows strictly to sb
    a1_fit = sb[["name"]].merge(a1, left_on="name", right_on="name_norm", how="left")
    dust_fit = sb[["name"]].merge(
        dust[["name", "b19_dr4_p50", "b19_dr4_sd", "ebv_e23", "ebv_gsp", "sfd"]], on="name", how="left"
    )
    fold_id, _ = make_spatial_folds(sb.ra, sb.dec, nside=4, n_folds=5)
    cv_fits = mcmc["cv_folds"]["fits"]

    # ---------- 4. Held-out 2-parameter inversion across band sets & models ----------
    band_sets = {
        "all11": (BANDS, 4, 1.0),
        "opt_nir": (["g", "r", "i", "z", "y", "J", "H", "Ks"], 4, 1.0),
        "opt_only": (["g", "r", "i", "z", "y"], 4, 1.0),
    }
    cv_out = {"n_folds": 5, "nside": 4, "fold_sizes": mcmc["cv_folds"]["fold_sizes"], "band_sets": {}}
    held_frames = {}
    for bs_name, (blist, mb, mlv) in band_sets.items():
        cv_out["band_sets"][bs_name] = {}
        for mod_key, use_tau in (("base", False), ("tau_f0", True), ("tau_f15", True)):
            parts = []
            for f in range(5):
                coef = cv_fits[f"f{f}_{mod_key}"]
                tau = float(coef["tau"]) if use_tau else 0.0
                mask = fold_id == f
                inv = invert_gls(a1_fit.loc[mask], coef, blist, tau=tau, min_bands=mb, min_lever=mlv)
                inv["idx"] = np.flatnonzero(mask)
                parts.append(inv)
            df_h = pd.concat(parts, ignore_index=True).sort_values("idx").reset_index(drop=True)
            held_frames[(bs_name, mod_key)] = df_h

            d_b19 = df_h["ebv_hat"] - dust_fit["b19_dr4_p50"]
            d_a1 = df_h["ebv_hat"] - sb["ebv"]
            d_e23 = df_h["ebv_hat"] - dust_fit["ebv_e23"]
            d_mu = df_h["mu_hat"] - sb["mu_dr4"]
            hi_sn = (sb["poe_dr4"] > 50.0).to_numpy()
            hi_ebv = (sb["ebv"] > 0.5).to_numpy()

            m_all = eval_1d(d_mu, df_h["mu_sd"], sb["mu_dr4_sd"])
            m_all["dist_frac_mad_pct"] = float(100.0 * np.log(10.0) / 5.0 * m_all["mad_sigma"])
            m_all["dist_frac_deconv_pct"] = float(100.0 * np.log(10.0) / 5.0 * m_all["deconv_mad"])
            m_hisn = eval_1d(d_mu[hi_sn], df_h["mu_sd"][hi_sn], sb["mu_dr4_sd"][hi_sn])
            m_hisn["dist_frac_mad_pct"] = float(100.0 * np.log(10.0) / 5.0 * m_hisn["mad_sigma"])
            m_hisn["dist_frac_deconv_pct"] = float(100.0 * np.log(10.0) / 5.0 * m_hisn["deconv_mad"])

            cv_out["band_sets"][bs_name][mod_key] = {
                "n_bands_med": float(np.nanmedian(df_h.loc[df_h["ebv_hat"].notna(), "n_bands"])),
                "ebv_vs_b19_dr4": eval_1d(d_b19, df_h["ebv_sd"], dust_fit["b19_dr4_sd"]),
                "ebv_vs_a1": eval_1d(d_a1, df_h["ebv_sd"], sb["ebv_err"]),
                "ebv_vs_e23": eval_1d(d_e23, df_h["ebv_sd"], None),
                "mu_vs_dr4_all": m_all,
                "mu_vs_dr4_poe50": m_hisn,
                "cov_b19_dr4": eval_cov_me(d_mu, d_b19, df_h["corr_me"]),
                "cov_b19_poe50": eval_cov_me(d_mu[hi_sn], d_b19[hi_sn], df_h["corr_me"][hi_sn]),
                "cov_e23": eval_cov_me(d_mu, d_e23, df_h["corr_me"]),
                "hi_ebv_gt05": {
                    "ebv_vs_b19_dr4": eval_1d(d_b19[hi_ebv], df_h["ebv_sd"][hi_ebv], dust_fit["b19_dr4_sd"][hi_ebv]),
                    "mu_vs_dr4": eval_1d(d_mu[hi_ebv], df_h["mu_sd"][hi_ebv], sb["mu_dr4_sd"][hi_ebv]),
                    "cov_b19": eval_cov_me(d_mu[hi_ebv], d_b19[hi_ebv], df_h["corr_me"][hi_ebv]),
                },
            }

    # ---------- 5. Held-out red-optical (r-y) predictive distance model & low-Z / 50 kpc halo forecast ----------
    R_opt = model.ext_coeff(OPT_RED, 3.1)
    logp_all = np.log10(sb["period_h"].to_numpy(float) / model.P0_HOURS)
    ebv_all = sb["ebv"].to_numpy(float)
    ebv_err_all = sb["ebv_err"].to_numpy(float)
    m_opt = a1_fit[[f"{b}mag" for b in OPT_RED]].to_numpy(float)
    e_opt = a1_fit[[f"e_{b}mag" for b in OPT_RED]].to_numpy(float)

    def eval_red_opt(fold_model_prefix: str, use_tau: bool = False, feh_col: str | None = None,
                     extra_noise: np.ndarray | None = None):
        mu_hat = np.full(len(sb), np.nan)
        mu_sd = np.full(len(sb), np.nan)
        for f in range(5):
            coef = cv_fits[f"f{f}_{fold_model_prefix}"]
            tau = float(coef["tau"]) if use_tau else 0.0
            idx_b = [coef["bands"].index(b) for b in OPT_RED]
            M0 = np.array([coef["M0"][j] for j in idx_b])
            al = np.array([coef["alpha"][j] for j in idx_b])
            sb_ = np.array([coef["sigma_int"][j] for j in idx_b])
            beta = np.array([coef["beta"][j] for j in idx_b]) if (feh_col is not None and "beta" in coef) else np.zeros(len(OPT_RED))

            mask = fold_id == f
            m_f = m_opt[mask]
            e_f = e_opt[mask] if extra_noise is None else np.hypot(e_opt[mask], extra_noise[mask])
            lp_f = logp_all[mask]
            eb_f = ebv_all[mask]
            ebe_f = ebv_err_all[mask]
            z_f = (sb.loc[mask, feh_col].to_numpy(float) - FEH_PIVOT) if feh_col is not None else np.zeros(mask.sum())

            y = m_f - M0[None, :] - np.outer(lp_f, al) - np.outer(eb_f, R_opt) - np.outer(z_f, beta)
            ok = np.isfinite(y) & np.isfinite(e_f)
            # Include extinction uncertainty propagated through R_opt (correlated across bands, or per-band diag)
            v = np.where(ok, e_f, 0.0) ** 2 + sb_[None, :] ** 2
            w = np.where(ok, 1.0 / v, 0.0)
            Sw = w.sum(1)
            good = ok.sum(1) >= 2
            # Common-mode variance: tau^2 + (sum w)^-1 + (mean_w R_opt * ebv_err)^2
            R_eff = np.where(good, (w * R_opt[None, :]).sum(1) / np.where(good, Sw, 1.0), 0.0)
            mu_p = np.where(good, (w * np.where(ok, y, 0.0)).sum(1) / np.where(good, Sw, 1.0), np.nan)
            var_p = np.where(good, tau**2 + 1.0 / np.where(good, Sw, 1.0) + (R_eff * ebe_f) ** 2, np.nan)
            mu_hat[mask] = mu_p
            mu_sd[mask] = np.sqrt(var_p)
        return mu_hat, mu_sd

    halo_out: dict = {"red_optical_cv": {}, "low_metallicity_cv": {}, "stream_50kpc": {}}
    hi_sn = (sb["poe_dr4"] > 50.0).to_numpy()
    for name, pref, ut in (("base_indep", "base", False), ("tau_f0", "tau_f0", True), ("tau_f15", "tau_f15", True)):
        mh, ms = eval_red_opt(pref, use_tau=ut)
        dmu = mh - sb["mu_dr4"].to_numpy()
        r_all = eval_1d(dmu, ms, sb["mu_dr4_sd"].to_numpy())
        r_sn = eval_1d(dmu[hi_sn], ms[hi_sn], sb["mu_dr4_sd"].to_numpy()[hi_sn])
        pct = 100.0 * np.log(10.0) / 5.0
        for r in (r_all, r_sn):
            r["bias_pct"] = float(pct * r["median"])
            r["mad_pct"] = float(pct * r["mad_sigma"])
            r["rms_pct"] = float(pct * r["rms"])
            r["deconv_mad_pct"] = float(pct * r["deconv_mad"])
            r["deconv_rms_pct"] = float(pct * r["deconv_rms"])
            r["pred_sd_med_pct"] = float(pct * r["pred_sd_med"])
        halo_out["red_optical_cv"][name] = {"all": r_all, "poe50": r_sn}
        if name == "tau_f0":
            tau_f0_dmu, tau_f0_sd = dmu, ms
        elif name == "tau_f15":
            tau_f15_dmu, tau_f15_sd = dmu, ms

    # Mean training-fold tau (f=0 and f=15)
    halo_out["cv_tau_f0_mean"] = float(np.mean([cv_fits[f"f{f}_tau_f0"]["tau"] for f in range(5)]))
    halo_out["cv_tau_f15_mean"] = float(np.mean([cv_fits[f"f{f}_tau_f15"]["tau"] for f in range(5)]))

    # Held-out low-metallicity evaluation (W11)
    mh_noz, ms_noz = eval_red_opt("base", use_tau=False, feh_col=None)
    mh_lam, _ = eval_red_opt("lamost", use_tau=False, feh_col="feh")
    mh_xp_on_xp, _ = eval_red_opt("xp", use_tau=False, feh_col="mh_clip")
    # Also apply XP calibration to LAMOST [Fe/H] and LAMOST calibration to XP [M/H] on metal-poor subsets
    mh_lam_on_xp, _ = eval_red_opt("lamost", use_tau=False, feh_col="mh_clip")
    mh_xp_on_lam, _ = eval_red_opt("xp", use_tau=False, feh_col="feh")

    pct = 100.0 * np.log(10.0) / 5.0
    for sub_name, mask_z, z_col in (
        ("lamost_lt_m03", (sb["feh"] < -0.3).to_numpy(), "feh"),
        ("lamost_lt_m05", (sb["feh"] < -0.5).to_numpy(), "feh"),
        ("xp_lt_m03", (sb["mh_clip"] < -0.3).to_numpy(), "mh_clip"),
        ("xp_lt_m05", (sb["mh_clip"] < -0.5).to_numpy(), "mh_clip"),
    ):
        d_noz = (mh_noz - sb["mu_dr4"].to_numpy())[mask_z]
        sub_d = {
            "n": int(mask_z.sum()),
            "z_med": float(np.nanmedian(sb.loc[mask_z, z_col])),
            "no_z_bias_mag": float(np.nanmedian(d_noz)),
            "no_z_bias_pct": float(pct * np.nanmedian(d_noz)),
            "no_z_mad_mag": float(robust_sd(d_noz)),
            "no_z_mad_pct": float(pct * robust_sd(d_noz)),
        }
        if z_col == "feh":
            for k, arr in (("lamost_plz", mh_lam), ("xp_plz_with_lamost_z", mh_xp_on_lam), ("xp_plz_with_xp_z", mh_xp_on_xp)):
                dd = (arr - sb["mu_dr4"].to_numpy())[mask_z]
                sub_d[k] = {
                    "bias_mag": float(np.nanmedian(dd)), "bias_pct": float(pct * np.nanmedian(dd)),
                    "mad_mag": float(robust_sd(dd)), "mad_pct": float(pct * robust_sd(dd)),
                }
        else:
            for k, arr in (("xp_plz", mh_xp_on_xp), ("lamost_plz_with_xp_z", mh_lam_on_xp)):
                dd = (arr - sb["mu_dr4"].to_numpy())[mask_z]
                sub_d[k] = {
                    "bias_mag": float(np.nanmedian(dd)), "bias_pct": float(pct * np.nanmedian(dd)),
                    "mad_mag": float(robust_sd(dd)), "mad_pct": float(pct * robust_sd(dd)),
                }
        halo_out["low_metallicity_cv"][sub_name] = sub_d

    # 50 kpc Rubin/LSST forward photometric-noise simulation & statistical vs systematic budget
    # At 50 kpc (mu=18.49), r ~ 20.35 mag; single-visit LSST photometric errors in r,i,z,y ~ (0.008, 0.012, 0.020, 0.035) mag
    # (Ivezić+2019 Eq. 5 with m5 = 24.5, 24.0, 23.3, 22.1; over ~100 visits mean-mag phot error is << 0.01 mag)
    lsst_1v_err = np.array([0.008, 0.012, 0.020, 0.035])
    rng = np.random.default_rng(SEED + 5050)
    # Use held-out empirical residuals on high-S/N stars + realistic 50 kpc single-visit phot noise
    ok_res = np.isfinite(tau_f15_dmu) & np.isfinite(tau_f15_sd)
    emp_res = tau_f15_dmu[ok_res]
    emp_plx_sd = sb["mu_dr4_sd"].to_numpy()[ok_res]
    emp_pred_sd = tau_f15_sd[ok_res]
    # Add extra 50 kpc single-visit weighted-average photometric noise (~0.006 mag across r-y, tiny vs tau~0.27!)
    w_lsst = 1.0 / (lsst_1v_err**2 + 0.06**2)
    sig_phot_50 = float(np.sqrt(1.0 / w_lsst.sum()))
    emp_res_50 = emp_res + rng.normal(0.0, sig_phot_50, len(emp_res))

    ens = {}
    for N_ens in (10, 25, 50):
        idx_e = rng.integers(0, len(emp_res_50), size=(4000, N_ens))
        means = emp_res_50[idx_e].mean(axis=1)
        meds = np.median(emp_res_50[idx_e], axis=1)
        pred_ens_sd = np.sqrt((emp_pred_sd[idx_e] ** 2 + emp_plx_sd[idx_e] ** 2).sum(axis=1)) / N_ens
        ens[f"N{N_ens}"] = {
            "mean_rms_pct": float(pct * np.std(means, ddof=1)),
            "mean_mad_pct": float(pct * robust_sd(means)),
            "median_mad_pct": float(pct * robust_sd(meds)),
            "pred_sd_pct": float(pct * np.median(pred_ens_sd)),
            "cov68_mean": float(np.mean(np.abs(means - np.median(emp_res_50)) <= pred_ens_sd)),
            "cov95_mean": float(np.mean(np.abs(means - np.median(emp_res_50)) <= 1.96 * pred_ens_sd)),
        }

    # Explicit shared systematic budget in red-optical r-y
    # Compare LAMOST vs XP optical-red mean beta from Table 4 (exp3_feh_fits.csv)
    feh_csv = pd.read_csv(RESULTS / "exp3_feh_fits.csv")
    b_lam_opt = float(feh_csv[(feh_csv.case == "same-star LAMOST") & (feh_csv.band.isin(OPT_RED))]["beta"].mean())
    b_xp_same_opt = float(feh_csv[(feh_csv.case == "same-star XP mh_gspphot") & (feh_csv.band.isin(OPT_RED))]["beta"].mean())
    b_xp_all_opt = float(feh_csv[(feh_csv.case == "all XP mh_gspphot") & (feh_csv.band.isin(OPT_RED))]["beta"].mean())
    halo_out["stream_50kpc"] = {
        "lsst_1v_ry_err_mag": lsst_1v_err.tolist(),
        "combined_phot_noise_mag": sig_phot_50,
        "single_star_deconv_mad_pct": halo_out["red_optical_cv"]["tau_f15"]["all"]["deconv_mad_pct"],
        "single_star_deconv_rms_pct": halo_out["red_optical_cv"]["tau_f15"]["all"]["deconv_rms_pct"],
        "single_star_pred_tau_f15_pct": halo_out["red_optical_cv"]["tau_f15"]["all"]["pred_sd_med_pct"],
        "single_star_pred_tau_f0_pct": halo_out["red_optical_cv"]["tau_f0"]["all"]["pred_sd_med_pct"],
        "ensembles": ens,
        "sys_beta_opt": {
            "lamost_ry_mean": b_lam_opt,
            "xp_same_ry_mean": b_xp_same_opt,
            "xp_all_ry_mean": b_xp_all_opt,
            "lamost_minus_xp_all_mag_per_dex": float(b_lam_opt - b_xp_all_opt),
            "lamost_minus_xp_all_pct_per_dex": float(pct * abs(b_lam_opt - b_xp_all_opt)),
            "filter_transform_0015mag_pct": float(pct * 0.015),
        },
    }

    # ---------- 6. Far-disk forward model at 10 kpc, heavy reddening, R_V variation (Change 12) ----------
    # Take held-out calibration stars with full grizy+JHKs photometry, shift them to mu_target = 15.0 (10 kpc)
    # with added disk reddening dE ~ U(0.8, 1.4) (so total E_true ~ 1.0-1.7 mag), LSST-like optical errors + NIR errors,
    # g-band faint limit g < 25.0, and test both fixed R_V=3.1 and varying R_V ~ N(3.1, 0.3^2)
    rng_fd = np.random.default_rng(SEED + 1212)
    fd_bands_all = ["g", "r", "i", "z", "y", "J", "H", "Ks"]
    fd_opt = ["g", "r", "i", "z", "y"]
    # True underlying absolute magnitudes reconstructed from held-out stars' observed mags minus DR4 mu and map extinction
    R_fd_31 = model.ext_coeff(fd_bands_all, 3.1)
    a_fd, b_fd = model.ccm89_ab([model.LAMBDA_EFF[b] for b in fd_bands_all])
    m_all8 = a1_fit[[f"{b}mag" for b in fd_bands_all]].to_numpy(float)
    ok8 = np.isfinite(m_all8).all(axis=1)
    idx8 = np.flatnonzero(ok8)
    n8 = len(idx8)
    mu_true_fd = np.full(n8, 15.0)  # 10 kpc
    ebv_true_fd = rng_fd.uniform(0.8, 1.4, n8)
    # Intrinsic M_ij of real stars (retaining real instability-strip + mode dispersion!)
    M_real = m_all8[idx8] - sb["mu_dr4"].to_numpy()[idx8, None] - sb["ebv"].to_numpy()[idx8, None] * R_fd_31[None, :]
    # Realistic coadded / multi-epoch errors at 10 kpc + E~1.1 (LSST optical ~0.02 mag + depth-dependent faint noise; deep NIR ~0.03 mag)
    m5_fd = np.array([25.0, 24.5, 24.0, 23.3, 22.1, 20.5, 20.0, 19.5])

    far_disk_out = {"n_stars": int(n8), "d_kpc": 10.0, "mu_target": 15.0, "ebv_range": [0.8, 1.4], "cases": {}}
    for rv_sd, rv_tag in ((0.0, "fixed_RV"), (0.3, "var_RV_0p3")):
        rv_star = np.clip(rng_fd.normal(3.1, rv_sd, n8), 2.3, 4.5) if rv_sd > 0 else np.full(n8, 3.1)
        R_star = rv_star[:, None] * a_fd[None, :] + b_fd[None, :]
        m_clean = mu_true_fd[:, None] + M_real + ebv_true_fd[:, None] * R_star
        # Photometric error model: 0.015 floor + 0.2 * 10^(0.4*(m - m5))
        sig_m = np.hypot(0.015, 0.2 * 10.0 ** (0.4 * (m_clean - m5_fd[None, :])))
        m_obs = m_clean + rng_fd.normal(0.0, sig_m)
        # Censor stars fainter than m5 + 0.5 (undetected, especially in g!)
        undet = m_obs > (m5_fd[None, :] + 0.5)
        m_obs = np.where(undet, np.nan, m_obs)
        sig_m = np.where(undet, np.nan, sig_m)

        for bs_tag, blist in (("opt_only", fd_opt), ("opt_nir", fd_bands_all)):
            cols_i = [fd_bands_all.index(b) for b in blist]
            parts = []
            for f in range(5):
                coef = cv_fits[f"f{f}_tau_f0"]
                tau = float(coef["tau"])
                # Subset of idx8 in fold f
                loc = np.flatnonzero(fold_id[idx8] == f)
                inv = invert_gls(
                    a1_fit.iloc[idx8[loc]], coef, blist, tau=tau, min_bands=4, min_lever=1.0,
                    mag_override=m_obs[loc][:, cols_i], err_override=sig_m[loc][:, cols_i],
                )
                inv["loc"] = loc
                parts.append(inv)
            df_fd = pd.concat(parts, ignore_index=True).sort_values("loc").reset_index(drop=True)
            dmu_fd = df_fd["mu_hat"].to_numpy() - mu_true_fd
            deb_fd = df_fd["ebv_hat"].to_numpy() - ebv_true_fd
            rm = eval_1d(dmu_fd, df_fd["mu_sd"].to_numpy(), None)
            rm["dist_frac_mad_pct"] = float(pct * rm["mad_sigma"])
            re = eval_1d(deb_fd, df_fd["ebv_sd"].to_numpy(), None)
            rc = eval_cov_me(dmu_fd, deb_fd, df_fd["corr_me"].to_numpy())
            far_disk_out["cases"][f"{bs_tag}_{rv_tag}"] = {
                "n_valid": int(np.isfinite(dmu_fd).sum()),
                "pct_g_dropped": float(100.0 * np.mean(undet[:, 0])),
                "mu": rm, "ebv": re, "cov": rc,
            }

    return cv_out, halo_out, far_disk_out


# ---------------------------------------------------------------- Block 7: Dust harmonized (Change 7)

def compute_dust_harmonized(mcmc: dict) -> dict:
    t = pd.read_csv(RESULTS / "dust_compare.csv")
    a_nat = t["ebv_a1"].to_numpy(float)
    a_884 = B19_TO_EBV * a_nat
    b_dr3 = t["b19_dr3_p50"].to_numpy(float)
    ok_dr3 = np.isfinite(b_dr3) & (a_nat > 0.05)

    def comp(y, ref):
        y = np.asarray(y, float)
        d = y - ref
        ok = np.isfinite(d)
        med = float(np.median(d[ok]))
        mad = float(1.4826 * np.median(np.abs(d[ok] - med)))
        ok_r = ok & (ref > 0.05)
        return {"n": int(ok.sum()), "median": med, "mad_sigma": mad, "ratio": float(np.median(y[ok_r] / ref[ok_r]))}

    out = {
        "scale": B19_TO_EBV,
        "a1_vs_b19_dr3_native": comp(b_dr3, a_nat),
        "harmonized_0884_comparisons": {
            "b19_dr4_0884": comp(B19_TO_EBV * t["b19_dr4_p50"], a_884),
            "e23": comp(t["ebv_e23"], a_884),
            "gsp": comp(t["ebv_gsp"], a_884),
            "sfd": comp(t["sfd"], a_884),
        },
    }
    # Summarize shifts from PyMC 0.884 refit and Green+2019 native vector refit (from mcmc)
    m0_csv = pd.read_csv(RESULTS / "m0_parallax_fits.csv")
    base4 = m0_csv[m0_csv.case == "DR4 bias"].set_index("band").loc[BANDS]
    base3 = m0_csv[m0_csv.case == "DR3 Z5"].set_index("band").loc[BANDS]
    h4 = mcmc["bayestar_harmonized"]["DR4_0884"]
    h3 = mcmc["bayestar_harmonized"]["DR3_0884"]
    g4 = mcmc["bayestar_harmonized"]["DR4_g19_native"]

    dM0_0884 = np.array(h4["M0"]) - base4["M0"].to_numpy()
    dM0_dr43_0884 = np.array(h4["M0"]) - np.array(h3["M0"])
    dM0_g19 = np.array(g4["M0"]) - base4["M0"].to_numpy()
    out["refit_0884_shifts_dr4"] = {
        b: {"dM0": float(dM0_0884[j]), "dalpha": float(h4["alpha"][j] - base4["alpha"].iloc[j]),
            "dM0_dr43": float(dM0_dr43_0884[j])}
        for j, b in enumerate(BANDS)
    }
    out["refit_0884_dM0_absmax"] = float(np.abs(dM0_0884).max())
    out["refit_0884_dr43_Ks"] = float(dM0_dr43_0884[BANDS.index("Ks")])
    out["refit_g19_native_shifts_dr4"] = {
        b: {"dM0": float(dM0_g19[j]), "dalpha": float(g4["alpha"][j] - base4["alpha"].iloc[j])}
        for j, b in enumerate(BANDS)
    }
    out["refit_g19_native_dM0_absmax"] = float(np.abs(dM0_g19).max())
    return out


# ---------------------------------------------------------------- Block 8: Metallicity block bootstrap (Change 9)

_WF: dict = {}


def _init_wf(md, plx4, feh, x0, fit_tau):
    _WF.clear()
    _WF.update(md=md, plx4=plx4, feh=feh, x0=x0, fit_tau=fit_tau)


def _boot_feh_one(idx):
    md = resample_mldata(_WF["md"], idx)
    p4 = (_WF["plx4"][0][idx], _WF["plx4"][1][idx])
    f = fit_exact_plx(md, *p4, fit_feh=True, feh=_WF["feh"][idx], fit_tau=_WF["fit_tau"], x0=_WF["x0"])
    return f["beta"] if fit_ok(f) else np.full(len(md.bands), np.nan)


def run_feh_block_boot(d, s, both, B_feh=200, workers=10):
    s_f = s.assign(mh_clip=s.mh_gspphot.clip(FEH_LO, FEH_HI))
    xp_ok = both & s_f.mh_clip.notna().to_numpy()
    lam_ok = xp_ok & s_f.feh.notna().to_numpy()
    ir_idx = [BANDS.index(b) for b in IR_BANDS]
    opt_idx = [BANDS.index(b) for b in OPT_RED]
    jks = BANDS.index("Ks")
    out = {}
    for lab, keep, col in (("lamost_330", lam_ok, "feh"), ("xp_330", lam_ok, "mh_clip"), ("xp_all", xp_ok, "mh_clip")):
        md, plx, st = ml_inputs(d, s_f, keep)
        feh_arr = st[col].to_numpy(float) - FEH_PIVOT
        rng = np.random.default_rng(SEED + 333 + len(st))
        g4 = healpix_groups(st.ra, st.dec, 4)
        draws_star = [rng.integers(0, len(st), len(st)) for _ in range(B_feh)]
        draws_hpx4 = [block_draw(g4, rng) for _ in range(B_feh)]
        out[lab] = {"n": int(len(st)), "n_pix4": int(len(np.unique(g4)))}
        for mode_tag, use_tau in (("base", False), ("tau", True)):
            pt = fit_exact_plx(md, *plx["DR4"], fit_feh=True, feh=feh_arr, fit_tau=use_tau)
            if not fit_ok(pt):
                raise RuntimeError(f"feh ExactML failed for {lab}/{mode_tag}")
            res_m = {
                "beta_Ks": float(pt["beta"][jks]),
                "beta_ir": float(pt["beta"][ir_idx].mean()),
                "beta_opt": float(pt["beta"][opt_idx].mean()),
            }
            if use_tau:
                res_m["tau"] = float(pt["tau"])
            for sch_name, dr in (("star", draws_star), ("hpx4", draws_hpx4)):
                with ProcessPoolExecutor(workers, initializer=_init_wf,
                                         initargs=(md, plx["DR4"], feh_arr, pt["theta"], use_tau)) as ex:
                    mat = np.array(list(ex.map(_boot_feh_one, dr, chunksize=4)))
                mat = mat[np.all(np.isfinite(mat), axis=1)]
                b_ks = mat[:, jks]
                b_ir = mat[:, ir_idx].mean(axis=1)
                b_opt = mat[:, opt_idx].mean(axis=1)
                res_m[sch_name] = {
                    "n_valid": int(len(mat)),
                    "beta_Ks_sd": float(b_ks.std(ddof=1)),
                    "beta_Ks_lo95": float(pt["beta"][jks] + np.percentile(b_ks - pt["beta"][jks], 2.5)),
                    "beta_Ks_hi95": float(pt["beta"][jks] + np.percentile(b_ks - pt["beta"][jks], 97.5)),
                    "beta_ir_sd": float(b_ir.std(ddof=1)),
                    "beta_ir_lo95": float(res_m["beta_ir"] + np.percentile(b_ir - res_m["beta_ir"], 2.5)),
                    "beta_ir_hi95": float(res_m["beta_ir"] + np.percentile(b_ir - res_m["beta_ir"], 97.5)),
                    "beta_opt_sd": float(b_opt.std(ddof=1)),
                }
            out[lab][mode_tag] = res_m
    return out


# ---------------------------------------------------------------- Main

def main(B: int = 300, workers: int = 10):
    t0 = time.time()
    mcmc_path = RESULTS / "exp5_mcmc.json"
    if not mcmc_path.exists():
        raise FileNotFoundError(f"{mcmc_path} not found; run scripts/exp5_mcmc.py first")
    mcmc = json.loads(mcmc_path.read_text())
    m0_csv = pd.read_csv(RESULTS / "m0_parallax_fits.csv")

    d, s, both = build_full()
    md, plx, st = ml_inputs(d, s, both)
    out: dict = {"B": B, "seed": SEED, "bands": BANDS}

    # 1. LSST saturation (W1)
    print("=== 1. LSST saturation distances (W1) ===", flush=True)
    out["lsst_saturation"] = compute_lsst_saturation(st, m0_csv)
    ls = out["lsst_saturation"]
    print(f"  d_sat(P0, E=0)={ls['d_sat_kpc_P0_E0']:.2f} kpc, sat frac={ls['sample_rmag']['pct_sat_lt16']:.1f}%", flush=True)

    # 2 & 10. Exact parallax-space paired bootstraps across all error models (W2, W10)
    print(f"\n=== 2 & 10. Exact parallax-space paired bootstraps (B={B}, W2 & W10) ===", flush=True)
    rng = np.random.default_rng(SEED)
    n = len(st)
    schemes = {
        "star": [rng.integers(0, n, n) for _ in range(B)],
        "hpx4": make_hpx_draws(st.ra, st.dec, nside=4, B=B, seed=SEED),
        "hpx8": make_hpx_draws(st.ra, st.dec, nside=8, B=B, seed=SEED),
    }

    # Nominal ExactML + draw-by-draw validation against direct PyMC block bootstrap
    f3_nom, f4_nom, mat_hpx4 = run_paired_exact_boot(md, plx, schemes["hpx4"], dict(), workers=workers)
    _, _, mat_star = run_paired_exact_boot(md, plx, schemes["star"], dict(), workers=workers)
    _, _, mat_hpx8 = run_paired_exact_boot(md, plx, schemes["hpx8"], dict(), workers=workers)

    p3_pymc = m0_csv[m0_csv.case == "DR3 Z5"].set_index("band").loc[BANDS]["M0"].to_numpy()
    p4_pymc = m0_csv[m0_csv.case == "DR4 bias"].set_index("band").loc[BANDS]["M0"].to_numpy()
    pymc_dM0 = p4_pymc - p3_pymc
    exact_dM0 = f4_nom["M0"] - f3_nom["M0"]
    ir_idx = [BANDS.index(b) for b in IR_BANDS]

    # Draw-by-draw comparison on first B_pymc hpx4 draws
    B_pymc = int(mcmc["pymc_block_boot"]["B"])
    pymc_draws = np.array(mcmc["pymc_block_boot"]["dM0_draws"])
    exact_draws_50 = mat_hpx4[:B_pymc, :len(BANDS)]
    diff_draws = pymc_draws - exact_draws_50

    nom_summ = {
        "star": summarize_paired_exact(f3_nom, f4_nom, mat_star, BANDS),
        "hpx4": summarize_paired_exact(f3_nom, f4_nom, mat_hpx4, BANDS),
        "hpx8": summarize_paired_exact(f3_nom, f4_nom, mat_hpx8, BANDS),
    }
    nom_summ["margin_ir_90"] = max(nom_summ["hpx4"]["margin_ir_90"], nom_summ["hpx8"]["margin_ir_90"])
    nom_summ["margin_all_90"] = max(nom_summ["hpx4"]["margin_all_90"], nom_summ["hpx8"]["margin_all_90"])

    print("  Running synthetic paired interval-coverage simulation (W2)...", flush=True)
    cov_sim = run_paired_coverage_sim(md, st, plx, f4_nom, n_sim=60, B_in=60, workers=workers)
    print("  coverage sim:", cov_sim, flush=True)

    out["exact_paired"] = {
        "point_vs_pymc": {
            "max_abs_dM0_all": float(np.abs(exact_dM0 - pymc_dM0).max()),
            "max_abs_dM0_ir": float(np.abs(exact_dM0[ir_idx] - pymc_dM0[ir_idx]).max()),
            "max_abs_M0_dr4": float(np.abs(f4_nom["M0"] - p4_pymc).max()),
            "max_abs_M0_dr3": float(np.abs(f3_nom["M0"] - p3_pymc).max()),
            "dM0_Ks_exact": float(exact_dM0[BANDS.index("Ks")]),
            "dM0_Ks_pymc": float(pymc_dM0[BANDS.index("Ks")]),
        },
        "pymc_vs_exact_50draws": {
            "B": B_pymc,
            "rmse_all": float(np.sqrt(np.mean(diff_draws**2))),
            "rmse_Ks": float(np.sqrt(np.mean(diff_draws[:, BANDS.index("Ks")] ** 2))),
            "max_abs_all": float(np.abs(diff_draws).max()),
            "max_abs_Ks": float(np.abs(diff_draws[:, BANDS.index("Ks")]).max()),
        },
        "nominal": nom_summ,
        "coverage_sim": cov_sim,
    }
    print(f"  nominal ExactML margins: IR=+-{nom_summ['margin_ir_90']:.3f}, all=+-{nom_summ['margin_all_90']:.3f}; "
          f"50-draw PyMC-ExactML RMSE={out['exact_paired']['pymc_vs_exact_50draws']['rmse_all']:.4f}", flush=True)

    # Alternative error models for W10
    err_models = {}
    for m_tag, kw in (
        ("floor15", dict(floor_mas=0.015)),
        ("tau", dict(fit_tau=True)),
        ("tau_floor15", dict(fit_tau=True, floor_mas=0.015)),
    ):
        m_res = {}
        for sch in ("star", "hpx4", "hpx8"):
            f3m, f4m, matm = run_paired_exact_boot(md, plx, schemes[sch], kw, workers=workers)
            m_res[sch] = summarize_paired_exact(f3m, f4m, matm, BANDS)
            if sch == "hpx4" and kw.get("fit_tau"):
                m_res["tau_dr3"] = float(f3m["tau"])
                m_res["tau_dr4"] = float(f4m["tau"])
        m_res["margin_ir_90"] = max(m_res["hpx4"]["margin_ir_90"], m_res["hpx8"]["margin_ir_90"])
        m_res["margin_all_90"] = max(m_res["hpx4"]["margin_all_90"], m_res["hpx8"]["margin_all_90"])
        err_models[m_tag] = m_res
        print(f"  {m_tag:12s}: dM0_Ks={m_res['hpx4']['by_band']['Ks']['dM0']:+.4f}+/-{m_res['hpx4']['by_band']['Ks']['dM0_sd']:.4f} "
              f"IR_margin=+-{m_res['margin_ir_90']:.3f} all_margin=+-{m_res['margin_all_90']:.3f}", flush=True)
    out["paired_error_models"] = err_models

    # 3. Free residual parallax offset sensitivity & recovery simulations (W5)
    print("\n=== 3. Free residual parallax offset (dplx) sensitivity & simulations (W5) ===", flush=True)
    B_dp = min(200, B)
    dp_out: dict = {"B": B_dp, "real_data": {}}
    for tag, kw in (
        ("baseline_flat_mu", dict(fit_dplx=True, fit_tau=False, pop_mu=False, floor_mas=0.0)),
        ("tau_pop_mu", dict(fit_dplx=True, fit_tau=True, pop_mu=True, floor_mas=0.0)),
    ):
        dp_out["real_data"][tag] = {}
        for sch in ("star", "hpx4"):
            f3d, f4d, matd = run_paired_exact_boot(md, plx, schemes[sch][:B_dp], kw, workers=workers)
            dp_out["real_data"][tag][sch] = summarize_paired_exact(f3d, f4d, matd, BANDS)
        r4 = dp_out["real_data"][tag]["hpx4"]
        print(f"  free dplx {tag:18s}: DR3={r4['dplx']['dr3']:+.1f}+/-{r4['dplx']['dr3_sd']:.1f} "
              f"DR4={r4['dplx']['dr4']:+.1f}+/-{r4['dplx']['dr4_sd']:.1f} uas | "
              f"dM0_Ks={r4['by_band']['Ks']['dM0']:+.4f}+/-{r4['by_band']['Ks']['dM0_sd']:.4f}", flush=True)

    # Extra single-point diagnostics (f15_flat_mu, tau_flat_mu, tau_f15_pop_mu)
    dp_out["real_data"]["point_checks"] = {}
    jks = BANDS.index("Ks")
    for tag, kw in (
        ("f15_flat_mu", dict(fit_dplx=True, fit_tau=False, pop_mu=False, floor_mas=0.015)),
        ("tau_flat_mu", dict(fit_dplx=True, fit_tau=True, pop_mu=False, floor_mas=0.0)),
        ("tau_f15_pop_mu", dict(fit_dplx=True, fit_tau=True, pop_mu=True, floor_mas=0.015)),
    ):
        g3 = fit_exact_plx(md, *plx["DR3"], **kw)
        g4 = fit_exact_plx(md, *plx["DR4"], **kw)
        dp_out["real_data"]["point_checks"][tag] = {
            "dr3_dplx": float(g3["dplx_uas"]), "dr4_dplx": float(g4["dplx_uas"]),
            "M0_Ks_dr3": float(g3["M0"][jks]), "M0_Ks_dr4": float(g4["M0"][jks]),
            "dM0_Ks": float(g4["M0"][jks] - g3["M0"][jks]),
        }

    print("  Running offset-recovery simulations (6 scenarios x 3 true offsets x 25 realizations)...", flush=True)
    dp_out["recovery_sims"] = run_dplx_recovery_sims(md, plx, f4_nom, n_sim=25, workers=workers)
    for sc, vals in dp_out["recovery_sims"].items():
        v0 = vals["true_0"]
        v25 = vals["true_25"]
        print(f"    sim {sc:18s}: true=0 -> DR3={v0['dr3_med']:+5.1f} DR4={v0['dr4_med']:+5.1f} dM0={v0['dM0_Ks_med']:+.3f} | "
              f"true=+25 -> DR3={v25['dr3_med']:+5.1f} DR4={v25['dr4_med']:+5.1f}", flush=True)
    out["free_dplx"] = dp_out

    # 4, 5, 6. Spatial CV, predictive halo/low-Z, far-disk (W3, W4, W11, W12)
    print("\n=== 4-6. Spatial CV, halo/low-Z forecast, and far-disk forward test (W3, W4, W11, W12) ===", flush=True)
    cv_out, halo_out, fd_out = compute_spatial_cv_and_halo(s, both, mcmc)
    out["spatial_cv"] = cv_out
    out["predictive_halo"] = halo_out
    out["far_disk"] = fd_out
    c11 = cv_out["band_sets"]["all11"]["tau_f0"]
    copt = cv_out["band_sets"]["opt_only"]["tau_f0"]
    print(f"  CV all11 (tau_f0): E vs B19 MAD={c11['ebv_vs_b19_dr4']['mad_sigma']:.3f} (deconv {c11['ebv_vs_b19_dr4']['deconv_mad']:.3f}) "
          f"vs E23 MAD={c11['ebv_vs_e23']['mad_sigma']:.3f} | mu MAD={c11['mu_vs_dr4_all']['mad_sigma']:.3f} "
          f"cov68={c11['mu_vs_dr4_all']['cov68_total']:.2f} r(dmu,dE)={c11['cov_b19_dr4']['pearson_r']:+.2f}", flush=True)
    print(f"  CV opt_only (tau_f0): E vs B19 MAD={copt['ebv_vs_b19_dr4']['mad_sigma']:.3f} "
          f"mu MAD={copt['mu_vs_dr4_all']['mad_sigma']:.3f} r(dmu,dE)={copt['cov_b19_dr4']['pearson_r']:+.2f}", flush=True)
    print(f"  Red-opt CV (tau_f15): deconv MAD={halo_out['red_optical_cv']['tau_f15']['all']['deconv_mad_pct']:.1f}%, "
          f"pred_sd={halo_out['red_optical_cv']['tau_f15']['all']['pred_sd_med_pct']:.1f}%, "
          f"cov68={halo_out['red_optical_cv']['tau_f15']['all']['cov68_total']:.2f}, "
          f"cov95={halo_out['red_optical_cv']['tau_f15']['all']['cov95_total']:.2f}", flush=True)

    # 7. Dust harmonized (W7)
    print("\n=== 7. Bayestar19 0.884-harmonized dust comparisons & refit shifts (W7) ===", flush=True)
    out["dust_harmonized"] = compute_dust_harmonized(mcmc)
    dh = out["dust_harmonized"]
    print(f"  a1 vs b19_dr3_native ratio={dh['a1_vs_b19_dr3_native']['ratio']:.3f}; "
          f"0.884 e23 ratio={dh['harmonized_0884_comparisons']['e23']['ratio']:.2f}; "
          f"max|dM0(0.884)|={dh['refit_0884_dM0_absmax']:.3f} (Ks={dh['refit_0884_shifts_dr4']['Ks']['dM0']:+.3f})", flush=True)

    # 8. Metallicity spatial-block bootstraps (W9)
    print("\n=== 8. Metallicity HEALPix-4 spatial-block bootstraps (W9) ===", flush=True)
    out["feh_boot"] = run_feh_block_boot(d, s, both, B_feh=200, workers=workers)
    for k, v in out["feh_boot"].items():
        print(f"  {k:10s}: base beta_Ks={v['base']['beta_Ks']:+.3f} (hpx4 sd={v['base']['hpx4']['beta_Ks_sd']:.3f}) | "
              f"tau beta_Ks={v['tau']['beta_Ks']:+.3f} (hpx4 sd={v['tau']['hpx4']['beta_Ks_sd']:.3f})", flush=True)

    out["total_sec"] = float(time.time() - t0)

    # Atomic write
    path = RESULTS / "exp5_review2.json"
    text = json.dumps(out, indent=1, allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem + ".", suffix=".tmp.json")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise
    print(f"\nWrote {path} in {out['total_sec']:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    B_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    w_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    main(B=B_arg, workers=w_arg)
