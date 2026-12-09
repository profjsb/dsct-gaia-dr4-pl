"""Experiment 5a (PyMC): full NUTS diagnostics, extinction/reddening refits, metallicity error-model refits,
5-fold spatially separated CV training fits, and direct paired PyMC HEALPix-block bootstrap.

    uv run python p2_dsct_pl_relations/scripts/exp5_mcmc.py [B_pymc]
Writes results/exp5_mcmc.json. Reads cached Parquet / CSV inputs only.

Addresses Valency Review 2 (2026-12-09) Changes 2, 3, 4, 6, 7, 8, 9, and 11 with direct PyMC posterior sampling:
  diagnostics          Full ArviZ rank-normalized R-hat, bulk/tail ESS, divergences, and max-treedepth counts
                       across all reported fits in Tables 2-4, plus orthogonalized reparameterization of the
                       free-dplx fits (Change 8).
  mir_wangchen19       DR4 and DR3 11-band refits replacing extrapolated CCM89 W1-W3 coefficients with
                       Wang & Chen (2019, ApJ 877, 116, Table 3) (Change 6).
  bayestar_harmonized  DR4 and DR3 refits with 0.884-harmonized Bayestar19 E(B-V), plus a DR4 refit using
                       Green et al. (2019) Table 1's native extinction vector paired with Wang & Chen (2019)
                       for W1-W3 (Change 7).
  feh_pymc             330-star LAMOST, 330-star XP, and 1,155-star XP P-L-Z refits under (i) 15 uas floor,
                       (ii) analytically marginalized star-level common-mode tau, and (iii) conditional
                       errors-in-variables (EIV) propagation of LAMOST e_[Fe/H] (Change 9).
  cv_folds             5-fold spatially separated (HEALPix Nside=4) DR4 training-fold fits: baseline,
                       common-mode tau (f=0 and f=15 uas), LAMOST P-L-Z, and XP P-L-Z (Changes 3, 4, 11).
  pymc_block_boot      Direct paired HEALPix (Nside=4) spatial-block bootstrap of the primary PyMC DR3 and DR4
                       models on B_pymc draws (default 50), enabling draw-by-draw validation against the exact
                       nonlinear parallax-space ML estimator (Change 2).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import pandas as pd

SCRIPTS = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import model  # noqa: E402
from exp4_review import block_draw, healpix_groups  # noqa: E402
from exp_common import build_full  # noqa: E402
from p2common import RESULTS  # noqa: E402
from p2exp import gaia_band_obs, subset_plxdata  # noqa: E402

SEED = 20261209
FEH_LO, FEH_HI = -1.5, 0.8
FEH_PIVOT = -0.1
B19_TO_EBV = 0.884
# Wang & Chen (2019, ApJ, 877, 116, Table 3): A_lambda / A_V for WISE W1, W2, W3
WC19_AV = {"W1": 0.039, "W2": 0.026, "W3": 0.040}
# Green et al. (2019, ApJ, 887, 93, Table 1): native Bayestar19 extinction vector A_lambda / E_B19
# Plus Wang & Chen (2019) scaled to native Bayestar19 using A_V / E_B19 = 2.742 (Schlafly & Finkbeiner 2011)
G19_NATIVE_R = {
    "g": 3.518, "r": 2.617, "i": 1.971, "z": 1.549, "y": 1.263,
    "J": 0.7927, "H": 0.4690, "Ks": 0.3026,
    "W1": 2.742 * WC19_AV["W1"], "W2": 2.742 * WC19_AV["W2"], "W3": 2.742 * WC19_AV["W3"],
}
BANDS = ["g", "r", "i", "z", "y", "J", "H", "Ks", "W1", "W2", "W3"]
IR_BANDS = ["J", "H", "Ks", "W1", "W2"]
OPT_RED = ["r", "i", "z", "y"]


# ---------------------------------------------------------------- shared spatial partitions & draws

def make_spatial_folds(ra, dec, nside: int = 4, n_folds: int = 5) -> tuple[np.ndarray, list[list[int]]]:
    """Deterministic greedy balanced spatial partition by HEALPix pixels (zero pixel overlap across folds)."""
    pix = healpix_groups(ra, dec, nside)
    u, counts = np.unique(pix, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    fold_sizes = [0] * n_folds
    fold_pix: list[list[int]] = [[] for _ in range(n_folds)]
    pix_to_fold = {}
    for k in order:
        f = int(np.argmin(fold_sizes))
        p = int(u[k])
        fold_pix[f].append(p)
        pix_to_fold[p] = f
        fold_sizes[f] += int(counts[k])
    fold_id = np.array([pix_to_fold[int(p)] for p in pix], dtype=int)
    return fold_id, fold_pix


def make_hpx_draws(ra, dec, nside: int, B: int, seed: int = SEED) -> list[np.ndarray]:
    """Deterministic HEALPix spatial-block bootstrap index draws shared between PyMC and ExactML."""
    rng = np.random.default_rng(seed + 100 * nside)
    g = healpix_groups(ra, dec, nside)
    return [block_draw(g, rng) for _ in range(B)]


def resample_plxdata(pdat: model.PLData, idx: np.ndarray) -> model.PLData:
    """Resample a PLData object according to star index array ``idx`` (repeats allowed)."""
    idx = np.asarray(idx, int)
    st = pdat.stars.iloc[idx].reset_index(drop=True).copy()
    o = pdat.obs
    n = len(pdat.stars)
    order = np.argsort(o["star"].to_numpy(), kind="stable")
    counts = np.bincount(o["star"].to_numpy(), minlength=n)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    c = counts[idx]
    rows = order[np.repeat(starts[idx], c) + (np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c))]
    ob = o.iloc[rows].copy().reset_index(drop=True)
    ob["star"] = np.repeat(np.arange(len(idx)), c)
    return model.PLData(st, ob, list(pdat.bands))


# ---------------------------------------------------------------- model builder & diagnostics

def build_custom_model(
    pdat: model.PLData,
    *,
    R_override: dict[str, float] | None = None,
    fit_plx_offset: bool = False,
    orth_dplx: bool = False,
    plx_floor: float = 0.0,
    fit_tau: bool = False,
    fit_feh: bool = False,
    feh_pivot: float = FEH_PIVOT,
    eiv_feh: bool = False,
):
    """Flexible PyMC model extending model.build_model with custom R_j, orthogonalized dplx,
    analytically marginalized common-mode tau, and conditional EIV metallicity."""
    import pymc as pm
    import pytensor.tensor as pt

    if (R_override is None and not orth_dplx and not fit_tau and not eiv_feh):
        return model.build_model(
            pdat, mode="parallax", fit_plx_offset=fit_plx_offset,
            fit_feh=fit_feh, feh_pivot=feh_pivot, plx_floor=plx_floor,
        )

    st, ob = pdat.stars, pdat.obs
    ns = len(st)
    bidx = ob["band"].map({b: k for k, b in enumerate(pdat.bands)}).to_numpy()
    sidx = ob["star"].to_numpy()
    logp = np.log10(st["period_h"].to_numpy(float) / model.P0_HOURS)
    R = model.ext_coeff(pdat.bands, 3.1)
    if R_override is not None:
        for j, b in enumerate(pdat.bands):
            if b in R_override:
                R[j] = float(R_override[b])

    bias = st["plx_bias"].fillna(0.0).to_numpy(float) if "plx_bias" in st else np.zeros(ns)
    berr = st["plx_bias_err"].fillna(0.0).to_numpy(float) if "plx_bias_err" in st else np.zeros(ns)
    plxc = st["plx"].to_numpy(float) - bias
    plx_sd = np.sqrt(st["plx_err"].to_numpy(float) ** 2 + plx_floor**2 + berr**2)
    mu_init = np.clip(10.0 - 5.0 * np.log10(np.clip(plxc, 0.05, None)), 4.1, 17.9)
    mag_obs = ob["mag"].to_numpy(float)
    mag_err2 = ob["mag_err"].to_numpy(float) ** 2

    with pm.Model(coords={"band": pdat.bands, "star": np.arange(ns)}) as m:
        alpha = pm.Normal("alpha", 0.0, 5.0, dims="band")
        sint = pm.HalfNormal("sigma_int", 0.5, dims="band")
        ebv = pm.TruncatedNormal(
            "ebv", mu=st["ebv"].to_numpy(float), sigma=st["ebv_err"].to_numpy(float),
            lower=0.0, dims="star",
        )
        if fit_plx_offset:
            dplx = pm.Normal("dplx", 0.0, 0.03)
            if orth_dplx:
                # Decouple the linear dplx-mu-M0 ridge (unit Jacobian; exact same posterior inside mu in (4, 18))
                c_i = (5.0 / np.log(10.0)) / np.clip(plxc, 0.1, None)
                c_bar = float(np.median(c_i))
                M0_raw = pm.Normal("M0_raw", 0.0, 3.0, dims="band")
                mu_raw = pm.Uniform("mu_raw", 4.0, 18.0, dims="star", initval=mu_init)
                M0 = pm.Deterministic("M0", M0_raw - c_bar * dplx, dims="band")
                mu = pm.Deterministic("mu", mu_raw + c_i * dplx, dims="star")
                # Exact prior correction so p(M0) = N(0, 3^2) identically to un-reparameterized model
                pm.Potential("m0_prior_corr", -0.5 * pt.sum((M0**2 - M0_raw**2) / 9.0))
            else:
                M0 = pm.Normal("M0", 0.0, 3.0, dims="band")
                mu = pm.Uniform("mu", 4.0, 18.0, dims="star", initval=mu_init)
        else:
            dplx = 0.0
            M0 = pm.Normal("M0", 0.0, 3.0, dims="band")
            mu = pm.Uniform("mu", 4.0, 18.0, dims="star", initval=mu_init)

        pm.Normal("plx_obs", mu=10.0 ** ((10.0 - mu) / 5.0) + dplx, sigma=plx_sd, observed=plxc, dims="star")

        mpred = mu[sidx] + M0[bidx] + alpha[bidx] * logp[sidx] + ebv[sidx] * R[bidx]
        if fit_feh:
            beta = pm.Normal("beta_feh", 0.0, 1.0, dims="band")
            if eiv_feh:
                z0 = pm.Normal("z0", -0.1, 0.5)
                z1 = pm.Normal("z1", 0.0, 2.0)
                zsd = pm.HalfNormal("zsd", 0.5)
                z_obs = st["feh"].to_numpy(float)
                z_err = np.maximum(st["feh_err"].to_numpy(float), 1e-3)
                z_true = pm.Normal("z_true", mu=z0 + z1 * logp, sigma=zsd, dims="star", initval=z_obs)
                pm.Normal("feh_obs", mu=z_true, sigma=z_err, observed=z_obs, dims="star")
                feh_eff = z_true - feh_pivot
            else:
                feh_eff = st["feh"].to_numpy(float) - feh_pivot
            mpred = mpred + beta[bidx] * feh_eff[sidx]

        if fit_tau:
            tau = pm.HalfNormal("tau", 0.5)
            r = mag_obs - mpred
            v = mag_err2 + sint[bidx] ** 2
            w = 1.0 / v
            Sw = pt.inc_subtensor(pt.zeros(ns)[sidx], w)
            Swr = pt.inc_subtensor(pt.zeros(ns)[sidx], w * r)
            Swr2 = pt.inc_subtensor(pt.zeros(ns)[sidx], w * r * r)
            tau2 = tau**2
            ll_obs = -0.5 * pt.sum(pt.log(2.0 * np.pi * v))
            ll_star = -0.5 * pt.sum(pt.log(1.0 + tau2 * Sw) + Swr2 - (tau2 * Swr**2) / (1.0 + tau2 * Sw))
            pm.Potential("mag_ll", ll_obs + ll_star)
        else:
            pm.Normal("mag", mpred, pm.math.sqrt(mag_err2 + sint[bidx] ** 2), observed=mag_obs)
    return m


def arviz_diagnostics(idata, pub_vars=("alpha", "M0", "sigma_int", "dplx", "beta_feh", "tau")) -> dict:
    """Comprehensive ArviZ 1.x NUTS diagnostics for published parameters and latent star parameters."""
    import arviz as az

    post = idata.posterior
    vpub = [v for v in pub_vars if v in post]
    to_ds = lambda x: x.to_dataset() if hasattr(x, "to_dataset") else x

    rh = to_ds(az.rhat(idata, var_names=vpub))
    eb = to_ds(az.ess(idata, var_names=vpub, method="bulk"))
    et = to_ds(az.ess(idata, var_names=vpub, method="tail"))

    per_var = {}
    for v in vpub:
        per_var[v] = {
            "rhat_max": float(rh[v].max()),
            "ess_bulk_min": float(eb[v].min()),
            "ess_tail_min": float(et[v].min()),
        }
    rhat_par = max(vpub, key=lambda v: per_var[v]["rhat_max"])
    eb_par = min(vpub, key=lambda v: per_var[v]["ess_bulk_min"])
    et_par = min(vpub, key=lambda v: per_var[v]["ess_tail_min"])

    ss = idata.sample_stats
    div = int(ss["diverging"].values.sum())
    td = ss["reached_max_treedepth"].values
    n_tot = int(td.size)

    out = {
        "rhat_max": per_var[rhat_par]["rhat_max"],
        "rhat_par": rhat_par,
        "ess_bulk_min": per_var[eb_par]["ess_bulk_min"],
        "ess_bulk_par": eb_par,
        "ess_tail_min": per_var[et_par]["ess_tail_min"],
        "ess_tail_par": et_par,
        "divergences": div,
        "max_treedepth_count": int(td.sum()),
        "max_treedepth_frac": float(td.mean()),
        "n_draws_total": n_tot,
        "per_var": per_var,
    }

    # Also summarize star-level latent parameters (mu, ebv)
    vlat = [v for v in ("mu", "ebv", "z_true") if v in post]
    if vlat:
        rhl = to_ds(az.rhat(idata, var_names=vlat))
        ebl = to_ds(az.ess(idata, var_names=vlat, method="bulk"))
        etl = to_ds(az.ess(idata, var_names=vlat, method="tail"))
        out["latent"] = {
            "rhat_max": float(max(float(rhl[v].max()) for v in vlat)),
            "ess_bulk_min": float(min(float(ebl[v].min()) for v in vlat)),
            "ess_tail_min": float(min(float(etl[v].min()) for v in vlat)),
        }
    return out


def extract_posterior_summary(idata, bands: list[str]) -> dict:
    """Compact summary dict of per-band M0, alpha, sigma_int, optional beta_feh, dplx, tau."""
    post = idata.posterior
    out = {"bands": list(bands)}
    for k in ("M0", "alpha", "sigma_int"):
        arr = post[k].values  # (chain, draw, band)
        out[k] = [float(arr[:, :, j].mean()) for j in range(len(bands))]
        out[k + "_sd"] = [float(arr[:, :, j].std()) for j in range(len(bands))]
    if "beta_feh" in post:
        arr = post["beta_feh"].values
        out["beta"] = [float(arr[:, :, j].mean()) for j in range(len(bands))]
        out["beta_sd"] = [float(arr[:, :, j].std()) for j in range(len(bands))]
        ir_idx = [bands.index(b) for b in IR_BANDS if b in bands]
        opt_idx = [bands.index(b) for b in OPT_RED if b in bands]
        # Posterior draw-level mean across IR and red-optical bands (captures cross-band correlation!)
        ir_draws = arr[:, :, ir_idx].mean(axis=2)
        opt_draws = arr[:, :, opt_idx].mean(axis=2)
        out["beta_ir_mean"] = float(ir_draws.mean())
        out["beta_ir_sd"] = float(ir_draws.std())
        out["beta_opt_mean"] = float(opt_draws.mean())
        out["beta_opt_sd"] = float(opt_draws.std())
    if "dplx" in post:
        x = 1e3 * post["dplx"].values.ravel()
        out["dplx_uas"] = float(x.mean())
        out["dplx_sd_uas"] = float(x.std())
    if "tau" in post:
        x = post["tau"].values.ravel()
        out["tau"] = float(x.mean())
        out["tau_sd"] = float(x.std())
    return out


# ---------------------------------------------------------------- worker execution

def _run_job(job: dict) -> tuple[str, dict]:
    """Execute one PyMC fit in an isolated worker (cores=1, chains=4) with its own PyTensor cache."""
    os.environ["PYTENSOR_FLAGS"] = f"base_compiledir=/tmp/pt_exp5_{os.getpid()}"
    os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
    import pymc as pm

    t0 = time.time()
    pdat = job["pdat"]
    m = build_custom_model(pdat, **job["model_kw"])
    with m:
        idata = pm.sample(
            draws=job["draws"],
            tune=job["tune"],
            chains=job["chains"],
            cores=1,
            random_seed=job["seed"],
            target_accept=job.get("target_accept", 0.85),
            progressbar=False,
        )
    dt = time.time() - t0
    res = extract_posterior_summary(idata, pdat.bands)
    res["diag"] = arviz_diagnostics(idata)
    res["n_star"] = int(len(pdat.stars))
    res["draws"] = int(job["draws"])
    res["tune"] = int(job["tune"])
    res["chains"] = int(job["chains"])
    res["sec"] = float(dt)
    return job["key"], res


def run_jobs_parallel(jobs: list[dict], max_workers: int = 10, tag: str = "") -> dict[str, dict]:
    out = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
        futs = {ex.submit(_run_job, j): j["key"] for j in jobs}
        done = 0
        for fut in as_completed(futs):
            k, r = fut.result()
            out[k] = r
            done += 1
            d = r["diag"]
            print(
                f"  [{tag} {done}/{len(jobs)}] {k}: rhat={d['rhat_max']:.4f}({d['rhat_par']}) "
                f"ess_b={d['ess_bulk_min']:.0f}({d['ess_bulk_par']}) ess_t={d['ess_tail_min']:.0f} "
                f"div={d['divergences']} td={d['max_treedepth_count']} ({r['sec']:.1f}s)",
                flush=True,
            )
    print(f"[{tag}] finished {len(jobs)} jobs in {time.time() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------- main pipeline

def main(B_pymc: int = 50, workers: int = 10):
    t_all = time.time()
    d, s, both = build_full()
    zero = np.zeros(len(s))
    ruwe_ok = both & (s.ruwe4 < 1.4).to_numpy() & (s.ruwe3 < 1.4).to_numpy()
    strict_cut = (
        both
        & (s.ruwe4 < 1.1).to_numpy()
        & (s.ruwe3 < 1.1).to_numpy()
        & s.astrometric_params.isin([31, 95]).to_numpy()
        & (s.astrometric_excess_noise < 0.05).to_numpy()
    )
    s_feh = s.assign(mh_clip=s.mh_gspphot.clip(FEH_LO, FEH_HI))
    xp_ok = both & s_feh.mh_clip.notna().to_numpy()
    lam_ok = xp_ok & s_feh.feh.notna().to_numpy()

    def mk(keep, rel="DR4", raw=False, obs_extra=None, bands=None, extra_cols=None, ebv_scale=1.0):
        if rel == "DR4":
            plx, err = s.plx4.to_numpy(), s.e4.to_numpy()
            bias = zero if raw else s.bias4.fillna(0.0).to_numpy()
        else:
            plx, err = s.plx3.to_numpy(), s.e3.to_numpy()
            bias = zero if raw else s.z5.fillna(0.0).to_numpy()
        pdat = subset_plxdata(d, s_feh, keep, plx, err, bias, obs_extra=obs_extra, bands=bands, extra_cols=extra_cols)
        if ebv_scale != 1.0:
            pdat.stars["ebv"] = pdat.stars["ebv"] * ebv_scale
            pdat.stars["ebv_err"] = pdat.stars["ebv_err"] * ebv_scale
        return pdat

    out: dict = {"seed": SEED, "B_pymc": B_pymc, "bands": BANDS}

    # ================================================================
    # Block 1: Full ArviZ NUTS diagnostics across all reported fits (W8)
    # ================================================================
    print("\n=== Block 1: Full NUTS diagnostic audit (W8) ===", flush=True)
    gb_14_obs = gaia_band_obs(s, bands=("G", "BP", "RP"))
    gb_wg_obs = gaia_band_obs(s, bands=("WG",))
    diag_specs = [
        ("DR3 raw", mk(both, "DR3", raw=True), dict(), 1000, 1500, 0.85),
        ("DR3 Z5", mk(both, "DR3"), dict(), 1000, 1500, 0.85),
        ("DR4 raw", mk(both, "DR4", raw=True), dict(), 1000, 1500, 0.85),
        ("DR4 bias", mk(both, "DR4"), dict(), 1000, 1500, 0.85),
        ("DR4 bias [RUWE<1.4]", mk(ruwe_ok, "DR4"), dict(), 1000, 1500, 0.85),
        # Original un-reparameterized free-dplx (2000/2000) to expose ridge ESS explicitly
        ("DR3 Z5 + dplx (orig)", mk(both, "DR3"), dict(fit_plx_offset=True, orth_dplx=False), 2000, 2000, 0.85),
        ("DR4 bias + dplx (orig)", mk(both, "DR4"), dict(fit_plx_offset=True, orth_dplx=False), 2000, 2000, 0.85),
        # Orthogonalized reparameterization of free-dplx (W8 fix)
        ("DR3 Z5 + dplx (orth)", mk(both, "DR3"), dict(fit_plx_offset=True, orth_dplx=True), 2000, 2000, 0.90),
        ("DR4 bias + dplx (orth)", mk(both, "DR4"), dict(fit_plx_offset=True, orth_dplx=True), 2000, 2000, 0.90),
        ("DR3 Z5 + dplx [RUWE<1.4] (orth)", mk(ruwe_ok, "DR3"), dict(fit_plx_offset=True, orth_dplx=True), 2000, 2000, 0.90),
        ("DR4 bias + dplx [RUWE<1.4] (orth)", mk(ruwe_ok, "DR4"), dict(fit_plx_offset=True, orth_dplx=True), 2000, 2000, 0.90),
        # 15 uas floor & quality-cut fits
        ("DR3 all f=15", mk(both, "DR3"), dict(plx_floor=0.015), 1000, 1500, 0.85),
        ("DR4 all f=15", mk(both, "DR4"), dict(plx_floor=0.015), 1000, 1500, 0.85),
        ("DR4 cut f=15", mk(strict_cut, "DR4"), dict(plx_floor=0.015), 1000, 1500, 0.85),
        # Gaia bands
        ("11 + G BP RP", mk(both, "DR4", obs_extra=gb_14_obs, bands=BANDS + ["G", "BP", "RP"]), dict(), 1000, 1500, 0.85),
        ("11 + WG", mk(both, "DR4", obs_extra=gb_wg_obs, bands=BANDS + ["WG"]), dict(), 1000, 1500, 0.85),
        # Metallicity fits
        ("same-star no feh", mk(lam_ok, "DR4"), dict(), 1000, 1500, 0.85),
        ("same-star LAMOST", mk(lam_ok, "DR4", extra_cols={"feh": s_feh.feh.to_numpy()}), dict(fit_feh=True), 1000, 1500, 0.85),
        ("same-star XP", mk(lam_ok, "DR4", extra_cols={"feh": s_feh.mh_clip.to_numpy()}), dict(fit_feh=True), 1000, 1500, 0.85),
        ("all no feh", mk(xp_ok, "DR4"), dict(), 1000, 1500, 0.85),
        ("all XP", mk(xp_ok, "DR4", extra_cols={"feh": s_feh.mh_clip.to_numpy()}), dict(fit_feh=True), 1000, 1500, 0.85),
    ]
    diag_jobs = [
        {"key": k, "pdat": pd_, "model_kw": kw, "draws": dr, "tune": tu, "chains": 4, "seed": SEED + i, "target_accept": ta}
        for i, (k, pd_, kw, dr, tu, ta) in enumerate(diag_specs)
    ]
    out["diagnostics"] = run_jobs_parallel(diag_jobs, max_workers=workers, tag="W8-diag")

    # ================================================================
    # Block 2 & 3: Mid-IR extinction (W6) & Bayestar19 scale (W7)
    # ================================================================
    print("\n=== Block 2 & 3: Wang & Chen (2019) mid-IR & Bayestar19 scale refits (W6, W7) ===", flush=True)
    R_wc19 = {b: 3.1 * v for b, v in WC19_AV.items()}
    ext_specs = [
        ("wc19_DR4", mk(both, "DR4"), dict(R_override=R_wc19), 1000, 1500, 0.85),
        ("wc19_DR3", mk(both, "DR3"), dict(R_override=R_wc19), 1000, 1500, 0.85),
        ("b19_0884_DR4", mk(both, "DR4", ebv_scale=B19_TO_EBV), dict(), 1000, 1500, 0.85),
        ("b19_0884_DR3", mk(both, "DR3", ebv_scale=B19_TO_EBV), dict(), 1000, 1500, 0.85),
        ("g19_native_DR4", mk(both, "DR4"), dict(R_override=G19_NATIVE_R), 1000, 1500, 0.85),
    ]
    ext_jobs = [
        {"key": k, "pdat": pd_, "model_kw": kw, "draws": dr, "tune": tu, "chains": 4, "seed": SEED + 100 + i, "target_accept": ta}
        for i, (k, pd_, kw, dr, tu, ta) in enumerate(ext_specs)
    ]
    ext_res = run_jobs_parallel(ext_jobs, max_workers=workers, tag="W6/W7-ext")
    out["mir_wangchen19"] = {"R_wc19": R_wc19, "DR4": ext_res["wc19_DR4"], "DR3": ext_res["wc19_DR3"]}
    out["bayestar_harmonized"] = {
        "scale": B19_TO_EBV,
        "DR4_0884": ext_res["b19_0884_DR4"],
        "DR3_0884": ext_res["b19_0884_DR3"],
        "G19_native_R": G19_NATIVE_R,
        "DR4_g19_native": ext_res["g19_native_DR4"],
    }

    # ================================================================
    # Block 4: Metallicity robustness under alternative error models (W9)
    # ================================================================
    print("\n=== Block 4: Metallicity error-model & EIV PyMC refits (W9) ===", flush=True)
    pd_lam = mk(lam_ok, "DR4", extra_cols={"feh": s_feh.feh.to_numpy(), "feh_err": s_feh.feh_err.to_numpy()})
    pd_xps = mk(lam_ok, "DR4", extra_cols={"feh": s_feh.mh_clip.to_numpy()})
    pd_xpa = mk(xp_ok, "DR4", extra_cols={"feh": s_feh.mh_clip.to_numpy()})
    feh_specs = [
        ("lamost_f15", pd_lam, dict(fit_feh=True, plx_floor=0.015), 1000, 1500, 0.85),
        ("xp_same_f15", pd_xps, dict(fit_feh=True, plx_floor=0.015), 1000, 1500, 0.85),
        ("xp_all_f15", pd_xpa, dict(fit_feh=True, plx_floor=0.015), 1000, 1500, 0.85),
        ("lamost_tau", pd_lam, dict(fit_feh=True, fit_tau=True), 1500, 1500, 0.90),
        ("xp_same_tau", pd_xps, dict(fit_feh=True, fit_tau=True), 1500, 1500, 0.90),
        ("xp_all_tau", pd_xpa, dict(fit_feh=True, fit_tau=True), 1500, 1500, 0.90),
        ("lamost_eiv_f0", pd_lam, dict(fit_feh=True, eiv_feh=True), 1000, 1500, 0.90),
        ("lamost_eiv_f15", pd_lam, dict(fit_feh=True, eiv_feh=True, plx_floor=0.015), 1000, 1500, 0.90),
        ("lamost_eiv_tau", pd_lam, dict(fit_feh=True, eiv_feh=True, fit_tau=True), 1500, 1500, 0.90),
    ]
    feh_jobs = [
        {"key": k, "pdat": pd_, "model_kw": kw, "draws": dr, "tune": tu, "chains": 4, "seed": SEED + 200 + i, "target_accept": ta}
        for i, (k, pd_, kw, dr, tu, ta) in enumerate(feh_specs)
    ]
    out["feh_pymc"] = run_jobs_parallel(feh_jobs, max_workers=workers, tag="W9-feh")

    # ================================================================
    # Block 5: 5-fold spatially separated CV training fits (W3, W4, W11)
    # ================================================================
    print("\n=== Block 5: 5-fold spatial CV PyMC training fits (W3, W4, W11) ===", flush=True)
    sb = s_feh[both].reset_index(drop=True)
    fold_id, fold_pix = make_spatial_folds(sb.ra, sb.dec, nside=4, n_folds=5)
    both_idx = np.flatnonzero(both)
    cv_jobs = []
    for f in range(5):
        train_mask = np.zeros(len(s), dtype=bool)
        train_mask[both_idx[fold_id != f]] = True
        train_lam = train_mask & s_feh.feh.notna().to_numpy() & s_feh.mh_clip.notna().to_numpy()
        train_xp = train_mask & s_feh.mh_clip.notna().to_numpy()
        cv_jobs.append({"key": f"f{f}_base", "pdat": mk(train_mask, "DR4"), "model_kw": dict(),
                        "draws": 1000, "tune": 1200, "chains": 4, "seed": SEED + 300 + 10 * f, "target_accept": 0.85})
        cv_jobs.append({"key": f"f{f}_tau_f0", "pdat": mk(train_mask, "DR4"), "model_kw": dict(fit_tau=True),
                        "draws": 1200, "tune": 1500, "chains": 4, "seed": SEED + 301 + 10 * f, "target_accept": 0.90})
        cv_jobs.append({"key": f"f{f}_tau_f15", "pdat": mk(train_mask, "DR4"),
                        "model_kw": dict(fit_tau=True, plx_floor=0.015),
                        "draws": 1200, "tune": 1500, "chains": 4, "seed": SEED + 302 + 10 * f, "target_accept": 0.90})
        cv_jobs.append({"key": f"f{f}_lamost",
                        "pdat": mk(train_lam, "DR4", extra_cols={"feh": s_feh.feh.to_numpy()}),
                        "model_kw": dict(fit_feh=True),
                        "draws": 1000, "tune": 1200, "chains": 4, "seed": SEED + 303 + 10 * f, "target_accept": 0.85})
        cv_jobs.append({"key": f"f{f}_xp",
                        "pdat": mk(train_xp, "DR4", extra_cols={"feh": s_feh.mh_clip.to_numpy()}),
                        "model_kw": dict(fit_feh=True),
                        "draws": 1000, "tune": 1200, "chains": 4, "seed": SEED + 304 + 10 * f, "target_accept": 0.85})
    cv_res = run_jobs_parallel(cv_jobs, max_workers=workers, tag="W3/W4-CV")
    out["cv_folds"] = {
        "nside": 4,
        "n_folds": 5,
        "fold_sizes": [int((fold_id == f).sum()) for f in range(5)],
        "fold_pixels": fold_pix,
        "fits": cv_res,
    }

    # ================================================================
    # Block 6: Direct paired PyMC HEALPix (Nside=4) block bootstrap (W2)
    # ================================================================
    print(f"\n=== Block 6: Direct paired PyMC HEALPix-4 block bootstrap (B={B_pymc}, W2) ===", flush=True)
    pd_dr3_full = mk(both, "DR3")
    pd_dr4_full = mk(both, "DR4")
    draws_hpx4 = make_hpx_draws(sb.ra, sb.dec, nside=4, B=B_pymc, seed=SEED)
    boot_jobs = []
    for b_i, idx in enumerate(draws_hpx4):
        boot_jobs.append({
            "key": f"b{b_i:03d}_DR3", "pdat": resample_plxdata(pd_dr3_full, idx),
            "model_kw": dict(), "draws": 600, "tune": 1000, "chains": 4,
            "seed": SEED + 1000 + 2 * b_i, "target_accept": 0.85,
        })
        boot_jobs.append({
            "key": f"b{b_i:03d}_DR4", "pdat": resample_plxdata(pd_dr4_full, idx),
            "model_kw": dict(), "draws": 600, "tune": 1000, "chains": 4,
            "seed": SEED + 1001 + 2 * b_i, "target_accept": 0.85,
        })
    boot_res = run_jobs_parallel(boot_jobs, max_workers=workers, tag="W2-PyMCboot")

    # Assemble paired arrays (B_pymc, nb)
    nb = len(BANDS)
    dM0_mat = np.zeros((B_pymc, nb))
    dalpha_mat = np.zeros((B_pymc, nb))
    M0_dr3_mat = np.zeros((B_pymc, nb))
    M0_dr4_mat = np.zeros((B_pymc, nb))
    rhat_boot_max = 0.0
    div_boot_tot = 0
    for b_i in range(B_pymc):
        r3 = boot_res[f"b{b_i:03d}_DR3"]
        r4 = boot_res[f"b{b_i:03d}_DR4"]
        M0_dr3_mat[b_i] = r3["M0"]
        M0_dr4_mat[b_i] = r4["M0"]
        dM0_mat[b_i] = M0_dr4_mat[b_i] - M0_dr3_mat[b_i]
        dalpha_mat[b_i] = np.array(r4["alpha"]) - np.array(r3["alpha"])
        rhat_boot_max = max(rhat_boot_max, r3["diag"]["rhat_max"], r4["diag"]["rhat_max"])
        div_boot_tot += r3["diag"]["divergences"] + r4["diag"]["divergences"]

    # Point estimates from full PyMC fits in Block 1 (matches m0_parallax_fits.csv)
    p3 = np.array(out["diagnostics"]["DR3 Z5"]["M0"])
    p4 = np.array(out["diagnostics"]["DR4 bias"]["M0"])
    pt_dM0 = p4 - p3
    pt_dalpha = np.array(out["diagnostics"]["DR4 bias"]["alpha"]) - np.array(out["diagnostics"]["DR3 Z5"]["alpha"])

    boot_summ = {}
    for j, b in enumerate(BANDS):
        dev = dM0_mat[:, j] - pt_dM0[j]
        boot_summ[b] = {
            "dM0": float(pt_dM0[j]),
            "dM0_boot_mean": float(dM0_mat[:, j].mean()),
            "dM0_sd": float(dM0_mat[:, j].std(ddof=1)),
            "dM0_dev2.5": float(np.percentile(dev, 2.5)),
            "dM0_dev5": float(np.percentile(dev, 5.0)),
            "dM0_dev95": float(np.percentile(dev, 95.0)),
            "dM0_dev97.5": float(np.percentile(dev, 97.5)),
            "dM0_p5": float(np.percentile(dM0_mat[:, j], 5.0)),
            "dM0_p95": float(np.percentile(dM0_mat[:, j], 95.0)),
            "dM0_p2.5": float(np.percentile(dM0_mat[:, j], 2.5)),
            "dM0_p97.5": float(np.percentile(dM0_mat[:, j], 97.5)),
            "dalpha": float(pt_dalpha[j]),
            "dalpha_sd": float(dalpha_mat[:, j].std(ddof=1)),
            "M0_dr3_sd": float(M0_dr3_mat[:, j].std(ddof=1)),
            "M0_dr4_sd": float(M0_dr4_mat[:, j].std(ddof=1)),
        }
    up = lambda x: float(np.ceil(x * 1000.0 - 1e-9) / 1000.0)
    margin_ir = up(max(max(abs(boot_summ[b]["dM0_p5"]), abs(boot_summ[b]["dM0_p95"])) for b in IR_BANDS))
    margin_all = up(max(max(abs(boot_summ[b]["dM0_p5"]), abs(boot_summ[b]["dM0_p95"])) for b in BANDS))
    out["pymc_block_boot"] = {
        "nside": 4,
        "B": B_pymc,
        "rhat_max": float(rhat_boot_max),
        "divergences_total": int(div_boot_tot),
        "margin_ir_90": margin_ir,
        "margin_all_90": margin_all,
        "by_band": boot_summ,
        "dM0_draws": dM0_mat.tolist(),
        "dalpha_draws": dalpha_mat.tolist(),
    }

    out["total_sec"] = float(time.time() - t_all)

    # Atomic write
    path = RESULTS / "exp5_mcmc.json"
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
    B_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    w_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    main(B_pymc=B_arg, workers=w_arg)
