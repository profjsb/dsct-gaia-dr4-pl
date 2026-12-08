"""Experiment 4: robustness checks requested by the 2026-12 review of the P2 manuscript.

    uv run python p2_dsct_pl_relations/scripts/exp4_review.py [B]
Writes results/exp4_review.json. Reads cached Parquet only (dr3_match_tablea1, dr4_sample, control_dr4_vs_dr3).

All P-L refits use the maximum-likelihood twin of the PyMC model (ml_fit.py with free_ebv=True): a linearized
Gaussian parallax likelihood with the distance modulus and E(B-V) marginalised analytically, E(B-V) under an
untruncated Gaussian prior and no distance-modulus bounds (PyMC uses a bounded uniform mu and a truncated
E(B-V) prior), and the residual parallax offset fixed at zero. It reproduces the PyMC slopes and scatters
to <~0.01 and zero points to ~0.01 mag and runs in ~0.5 s, so it is used for resampling; the paper's headline numbers
stay the PyMC ones.

Blocks of the JSON:
  paired    DR4 - DR3 differences in M0_j and alpha_j on the same stars: point values and paired bootstrap
            intervals, resampling stars (iid) and HEALPix pixels (spatial blocks; nside 4 and 8).
  tau       a star-level common-mode (achromatic) residual tau added to the model, fitted per release.
  wesenheit R_W = A_WG / E(B-V) for W_G = G - 1.90 (BP - RP) with our CCM coefficients, and the W_G refit with it.
  xmatch    fit-sample stars with more than one DR3 candidate in the cone, and a refit without them.
  excess    the nested excess estimator with bootstrap intervals per subset, a G/colour-matched control, and a
            simulation-recovery test.
  feh       XP - LAMOST metallicity residual correlations, and the LAMOST / XP reliability (attenuation) ratios.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import model
import numpy as np
import pandas as pd
from exp_common import build_full
from ml_fit import LN10_5, MLData, fit_ml, make_mldata
from p2common import RESULTS
from p2exp import excess_sd, gaia_band_obs, nested_ok, subset_plxdata
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

RUWE = 1.4
G_BRIGHT = 12.0
EQUIV = 0.01            # equivalence margin on |Delta M0| (mag)
NSIDES = (4, 8)
K_MATCH = 3                     # control stars matched per delta Sct star
FEH_LO, FEH_HI = -1.5, 0.8
SEED = 20261206
FREE_EBV = True
# Casagrande & VandenBerg (2018) A_X / E(B-V) for G, BP, RP (their E(BP-RP)/E(B-V) = 1.339 is used in dust_compare)
CV18 = {"G": 2.740, "BP": 3.374, "RP": 2.035}


# ---------------------------------------------------------------- data

def ml_inputs(d, s, keep, obs_extra=None, bands=None):
    """MLData for ``keep`` plus the DR3 (Z5) and DR4 (bias) corrected parallaxes and errors (mas)."""
    pdat = subset_plxdata(d, s, keep, s.plx4.to_numpy(), s.e4.to_numpy(), s.bias4.fillna(0).to_numpy(),
                          obs_extra=obs_extra, bands=bands)
    st = pdat.stars
    md = make_mldata(st, pdat.obs, pdat.bands)
    plx = {"DR3": ((st.plx3 - st.z5).to_numpy(float), st.e3.to_numpy(float)),
           "DR4": ((st.plx4 - st.bias4).to_numpy(float), st.e4.to_numpy(float))}
    return md, plx, st


def resample_mldata(md: MLData, idx: np.ndarray) -> MLData:
    """MLData for stars ``idx`` (repeats allowed; star k of the result is original star idx[k])."""
    n = len(md.logp)
    order = np.argsort(md.star, kind="stable")
    counts = np.bincount(md.star, minlength=n)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    c = counts[idx]
    rows = order[np.repeat(starts[idx], c) + (np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c))]
    return MLData(np.repeat(np.arange(len(idx)), c), md.band[rows], md.mag[rows], md.mag_err[rows],
                  md.logp[idx], md.ebv[idx], md.R, md.bands,
                  None if md.ebv_err is None else md.ebv_err[idx])


def healpix_groups(ra, dec, nside):
    import healpy as hp
    return hp.ang2pix(nside, np.radians(90.0 - np.asarray(dec)), np.radians(np.asarray(ra)))


def block_draw(groups: np.ndarray, rng) -> np.ndarray:
    """Star indices from resampling the unique ``groups`` with replacement (all members of each drawn group)."""
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(u))]
    pick = rng.integers(0, len(u), len(u))
    return np.concatenate([members[k] for k in pick])


# ---------------------------------------------------------------- paired DR4 - DR3

def paired_fit(md, plx, x0=None):
    nb3 = 3 * len(md.bands)
    return {rel: refit_until_ok(lambda x, t, rel=rel: fit_ml(md, *plx[rel], inflate=False, x0=x, free_ebv=FREE_EBV),
                                nb3, x0, [])
            for rel in ("DR3", "DR4")}


_G = {}


def _init(md, plx, x0):
    _G.update(md=md, plx=plx, x0=x0)


def fit_ok(f) -> bool:
    """An optimizer result usable as a maximum: converged, finite objective and parameters."""
    return bool(f["success"]) and np.isfinite(f["nll"]) and np.all(np.isfinite(f["theta"]))


def _boot_one(args):
    idx = args
    md = resample_mldata(_G["md"], idx)
    plx = {k: (v[0][idx], v[1][idx]) for k, v in _G["plx"].items()}
    f = paired_fit(md, plx, _G["x0"])
    nb = len(md.bands)
    if not (fit_ok(f["DR3"]) and fit_ok(f["DR4"])):       # keep a draw only if both releases converged
        return np.full(5 * nb, np.nan)
    return np.concatenate([f["DR4"]["M0"] - f["DR3"]["M0"], f["DR4"]["alpha"] - f["DR3"]["alpha"],
                           f["DR4"]["s"] - f["DR3"]["s"], f["DR3"]["M0"], f["DR4"]["M0"]])


def paired_bootstrap(md, plx, draws: list[np.ndarray], x0, workers=None) -> np.ndarray:
    """(B, 5 nb) array of DR4 - DR3 [M0, alpha, s], then DR3 M0 and DR4 M0, over the index sets ``draws``.

    Rows are NaN where either release's fit failed to converge; summarize_paired drops and counts them."""
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(md, plx, x0)) as ex:
        return np.array(list(ex.map(_boot_one, draws, chunksize=8)))


BOOT_CACHE = RESULTS.parent / "data" / "exp4_boot_cache.npz"    # gitignored (*/data/)


def data_fingerprint(md, plx) -> bytes:
    """Bytes identifying the fit inputs, so cached bootstraps are reused only for identical data."""
    parts = [md.mag, md.mag_err, md.logp, md.ebv, md.R, *(a for k in sorted(plx) for a in plx[k])]
    if md.ebv_err is not None:
        parts.append(md.ebv_err)
    blob = [np.ascontiguousarray(md.star, np.int64), np.ascontiguousarray(md.band, np.int64)]   # obs -> star, band
    blob += [np.ascontiguousarray(a, float) for a in parts]
    meta = repr(([a.shape for a in blob], list(md.bands), sorted(plx), FREE_EBV)).encode()
    return meta + b"".join(a.tobytes() for a in blob)


def estimator_fingerprint() -> bytes:
    """Code (without docstrings or comments) of the functions that produce a bootstrap row, so a change to the
    likelihood, optimizer or resampling invalidates cached bootstraps while reporting-only changes keep them."""
    import ast
    import inspect
    import textwrap

    import ml_fit
    fns = (ml_fit.negloglike, ml_fit.fit_ml, refit_until_ok, paired_fit, fit_ok, _boot_one, resample_mldata)
    out = []
    for f in fns:                                   # code only: docstrings and comments do not change the key
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
        out.append(ast.unparse(tree))
    return "\n".join(out).encode() + repr(FREE_EBV).encode()


def _draws_key(draws, fp: bytes = b"") -> str:
    import hashlib
    h = hashlib.sha256(fp)
    for idx in draws:
        h.update(np.asarray(idx, np.int64).tobytes() + b"|")
    return h.hexdigest()


def cached_boot(schemes, fp: bytes, path=None) -> dict:
    """Bootstrap arrays saved by an earlier run whose resampling indices were identical (same B, seed) and whose fit
    inputs match ``fp`` (data_fingerprint);
    the bootstrap fits are by far the slowest step, so a rerun after a downstream fix reuses them."""
    path = path or BOOT_CACHE
    if not path.exists():
        return {}
    try:
        z = dict(np.load(path))
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as e:   # truncated or corrupt: recompute
        print(f"ignoring unreadable bootstrap cache {path}: {e}", flush=True)
        return {}
    return {lab: z[lab] for lab, draws in schemes.items()
            if lab in z and f"{lab}_key" in z and str(z[f"{lab}_key"]) == _draws_key(draws, fp)}


def save_boot(schemes, fp: bytes, lab, boot, path=None) -> None:
    """Merge one bootstrap array into the cache. The read-merge-replace runs under an exclusive lock, and each
    write goes to its own temporary file that atomically replaces the cache, so concurrent or interrupted runs
    never leave a truncated archive or drop each other's entries."""
    import fcntl
    import tempfile
    path = path or BOOT_CACHE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            old = dict(np.load(path)) if path.exists() else {}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            old = {}
        old.update({lab: boot, f"{lab}_key": np.array(_draws_key(schemes[lab], fp))})
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem + ".", suffix=".tmp.npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **old)
            os.replace(tmp, path)
        except BaseException:
            pathlib.Path(tmp).unlink(missing_ok=True)
            raise


def n_finite_rows(boot) -> int:
    return int(np.all(np.isfinite(boot), axis=1).sum())


def summarize_paired(point, boot, bands):
    """Per band: ML point DR4 - DR3 differences, bootstrap sd, and percentiles of (bootstrap - point).

    Intervals and equivalence tests are formed with the same (ML) estimator as their point values: ML point +
    centred percentile (dev_*). Draws with a failed fit (NaN rows) are dropped; ``n_valid`` counts the rest."""
    nb = len(bands)
    boot = boot[np.all(np.isfinite(boot), axis=1)]
    if len(boot) < 2:
        raise ValueError(f"need at least 2 converged bootstrap draws, got {len(boot)}")
    out = {"n_valid": int(len(boot))}
    for j, b in enumerate(bands):
        r = {}
        for k, (name, col) in enumerate((("dM0", j), ("dalpha", nb + j), ("ds", 2 * nb + j))):
            x = boot[:, col] - point[name][j]
            r[name] = float(point[name][j])                # ML point estimate
            r[name + "_sd"] = float(x.std(ddof=1))
            for q in (2.5, 5, 95, 97.5):
                r[f"{name}_dev{q:g}"] = float(np.percentile(x, q))
        if boot.shape[1] >= 5 * nb:                     # absolute zero points: bootstrap sd per release
            r["M0_dr3_sd"] = float(boot[:, 3 * nb + j].std(ddof=1))
            r["M0_dr4_sd"] = float(boot[:, 4 * nb + j].std(ddof=1))
        out[b] = r
    return out


# ---------------------------------------------------------------- common-mode residual

def common_mode_kfun(tail, plxc, sig):
    """sigma_eff such that the distance-modulus variance gains tau^2 (tail = [log tau])."""
    return np.sqrt(sig**2 + (np.exp(tail[0]) * plxc / LN10_5) ** 2)


def common_mode_floor_kfun(tail, plxc, sig):
    """common-mode tau plus an additive parallax floor f (tail = [log tau, log f_mas])."""
    return np.sqrt(sig**2 + np.exp(2 * tail[1]) + (np.exp(tail[0]) * plxc / LN10_5) ** 2)


def refit_until_ok(call, nb3, x0, tail0, tries=4):
    """Run ``call(x0, tail0)`` and, while the result is not converged, restart it from its own solution.

    L-BFGS-B can stop on its function-evaluation limit well short of the optimum (seen for the tau fits,
    where a restart lowered the nll by ~1); a restart from the returned theta then converges."""
    f = call(x0, tail0)
    for _ in range(tries - 1):
        if fit_ok(f):
            break
        f = call(f["theta"][:nb3], f["theta"][nb3:])
    return f


def fit_common_mode(md, plxc, sig, x0=None):
    nb3 = 3 * len(md.bands)
    base = refit_until_ok(lambda x, t: fit_ml(md, plxc, sig, inflate=False, x0=x, free_ebv=FREE_EBV), nb3, x0, [])
    tau = refit_until_ok(lambda x, t: fit_ml(md, plxc, sig, kfun=common_mode_kfun, tail0=t, tail_bounds=[(-9, 0)],
                                             tail_names=["log_tau"], x0=x, free_ebv=FREE_EBV),
                         nb3, base["theta"][:nb3], [np.log(0.08)])
    lt = tau["tail"]["log_tau"]
    # the joint model contains the tau-only one at f -> 0: start from the tau solution and keep the better of
    # the joint optimum and that nested (zero-floor) candidate, so the joint fit can never be worse
    floor = lambda x, t: fit_ml(md, plxc, sig, kfun=common_mode_floor_kfun, tail0=t, tail_bounds=[(-9, 0), (-12, -1)],
                                tail_names=["log_tau", "log_f"], x0=x, free_ebv=FREE_EBV)
    cands = [refit_until_ok(floor, nb3, tau["theta"][:nb3], [lt, lf]) for lf in (np.log(0.005), np.log(0.03))]
    zero = dict(tau, tail={"log_tau": lt, "log_f": -np.inf})    # exactly the tau-only fit: f = 0, same nll
    for f in (base, tau):
        if not fit_ok(f):
            raise RuntimeError(f"common-mode fit did not converge (nll={f['nll']})")
    conv = [c for c in cands if fit_ok(c)]
    if not conv:                                   # never report the nested baseline as a joint-fit result
        raise RuntimeError("no joint tau + floor fit converged")
    both = min(conv + [zero], key=lambda f: f["nll"])
    both = dict(both, n_joint_converged=len(conv), joint_is_nested=both is zero)
    return base, tau, both


# ---------------------------------------------------------------- Wesenheit

def wesenheit_rw(rv=3.1, coeff=model.WG_COEFF, table=None) -> float:
    """A_WG / E(B-V) = R_G - coeff (R_BP - R_RP): our CCM coefficients, or ``table`` (e.g. CV18)."""
    rg, rbp, rrp = (table[k] for k in ("G", "BP", "RP")) if table else model.ext_coeff(["G", "BP", "RP"], rv)
    return float(rg - coeff * (rbp - rrp))


def wesenheit_refit(d, s, keep, rws: dict):
    """DR4 W_G fits with R_WG = 0 (as in the paper) and with each R_W in ``rws`` ({label: value})."""
    obs = gaia_band_obs(s, bands=("WG",))
    md, plx, _ = ml_inputs(d, s, keep, obs_extra=obs, bands=list(d.bands) + ["WG"])
    j = md.bands.index("WG")
    res = {}
    for lab, r in {"R0": 0.0, **rws}.items():
        R = md.R.copy()
        R[j] = r
        m = MLData(md.star, md.band, md.mag, md.mag_err, md.logp, md.ebv, R, md.bands, md.ebv_err)
        f = refit_until_ok(lambda x, t, m=m: fit_ml(m, *plx["DR4"], inflate=False, x0=x, free_ebv=FREE_EBV),
                           3 * len(md.bands), None, [])
        if not fit_ok(f):
            raise RuntimeError(f"Wesenheit refit ({lab}) did not converge")
        res[lab] = {"R_W": r, "M0": float(f["M0"][j]), "alpha": float(f["alpha"][j]), "s": float(f["s"][j]),
                    "dM0": float(f["M0"][j] - res["R0"]["M0"]) if lab != "R0" else 0.0,
                    "dalpha": float(f["alpha"][j] - res["R0"]["alpha"]) if lab != "R0" else 0.0}
    res["ebv_mean"] = float(np.mean(md.ebv))
    res["mag_err"] = float(obs.mag_err.iloc[0])
    return res


# ---------------------------------------------------------------- excess estimator

def excess_us(df) -> float:
    return excess_sd(df["diff"].to_numpy() * 1e3, df.e3.to_numpy() * 1e3, df.e4.to_numpy() * 1e3)


def boot_excess(df, B, rng, groups=None, keep_vals=False) -> dict:
    point = excess_us(df)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(df), len(df)) if groups is None else block_draw(groups, rng)
        vals.append(excess_us(df.iloc[idx]))
    vals = np.array(vals)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    out = {"n": int(len(df)), "n_nested": int(nested_ok(df.e3.to_numpy(), df.e4.to_numpy()).sum()),
           "exc": float(point), "lo95": float(lo), "hi95": float(hi), "sd": float(np.nanstd(vals, ddof=1))}
    if keep_vals:
        out["_vals"] = vals
    return out


def diff_interval(a: dict, b: dict) -> dict:
    """a - b for two independent samples, from their bootstrap draws (``boot_excess(keep_vals=True)``)."""
    dv = a["_vals"] - b["_vals"]
    lo, hi = np.nanpercentile(dv, [2.5, 97.5])
    return {"diff": a["exc"] - b["exc"], "lo95": float(lo), "hi95": float(hi)}


def boot_matched(s, c, cols, B, rng, k=K_MATCH, distinct=True) -> dict:
    """Excess of a k-nearest matched control and of (delta Sct - matched control), with both samples resampled.

    Each draw resamples the delta Sct stars and, independently, the control catalogue, then re-matches, so the
    interval includes control-sample variation rather than conditioning on one catalogue. With ``distinct`` the
    resampled catalogue is reduced to unique source IDs before matching, so (as in the point estimate) every
    pulsator's k neighbours are k different stars; copies of one source cannot fill several slots. Both catalogues
    are first cut to rows the nested excess estimator uses (``nested_ok``), so every matched row contributes."""
    s = s[nested_ok(s.e3.to_numpy(), s.e4.to_numpy())].reset_index(drop=True)
    c = c[nested_ok(c.e3.to_numpy(), c.e4.to_numpy())].reset_index(drop=True)
    mc, _ = match_control(s, c, cols, k=k)
    point_c, point_s = excess_us(mc), excess_us(s)
    vc, vd = [], []
    for _ in range(B):
        si = s.iloc[rng.integers(0, len(s), len(s))].reset_index(drop=True)
        ci = c.iloc[rng.integers(0, len(c), len(c))]
        if distinct:
            ci = ci.drop_duplicates("source_id")
        ci = ci.reset_index(drop=True)
        degenerate = not (si[cols].to_numpy(float).std(0) > 0).all()    # e.g. one pulsator drawn every time
        if degenerate or np.isfinite(ci[cols].to_numpy(float)).all(1).sum() < k:   # or too few distinct controls
            vc.append(np.nan); vd.append(np.nan)
            continue
        m, _ = match_control(si, ci, cols, k=k)
        ec = excess_us(m)
        vc.append(ec)
        vd.append(excess_us(si) - ec)
    n_ok = int(np.isfinite(vd).sum())
    if n_ok < 2:
        raise ValueError(f"need at least 2 valid matched bootstrap draws, got {n_ok}")
    lo, hi = np.nanpercentile(vc, [2.5, 97.5])
    dlo, dhi = np.nanpercentile(vd, [2.5, 97.5])
    return {"n": int(len(mc)), "n_unique": int(mc.source_id.nunique()), "exc": float(point_c),
            "lo95": float(lo), "hi95": float(hi), "diff": float(point_s - point_c), "diff_lo95": float(dlo),
            "diff_hi95": float(dhi), "n_valid_draws": n_ok, "_mc": mc}


def _sim_catalog(rng, n, glo, ghi, f=0.02, start=0):
    """Synthetic catalogue: G-dependent DR3 errors, nested DR4 errors (0.6x), a common floor f (mas)."""
    g = rng.uniform(glo, ghi, n)
    e3 = 0.02 * 10 ** (0.2 * (g - 14)) + 0.01
    e4 = 0.6 * e3
    return pd.DataFrame({"g_mag": g, "bp_rp": rng.uniform(0.2, 0.9, n), "e3": e3, "e4": e4,
                         "diff": rng.normal(0, np.sqrt(e3**2 - e4**2 + f**2)), "source_id": start + np.arange(n)})


def matched_coverage(nsim, B, rng, n_s=300, n_c=4000) -> dict:
    """Coverage of boot_matched's 95% interval for (delta Sct - matched control) when the true difference is 0:
    pulsators span a narrower G range than the control, both share one floor, so matching is needed."""
    hits, sd_pt, half = [], [], []
    for _ in range(nsim):
        s, c = _sim_catalog(rng, n_s, 11, 15), _sim_catalog(rng, n_c, 9, 17, start=10**6)
        r = boot_matched(s, c, ["g_mag", "bp_rp"], B, rng)
        hits.append(r["diff_lo95"] < 0 < r["diff_hi95"])
        sd_pt.append(r["diff"])
        half.append((r["diff_hi95"] - r["diff_lo95"]) / 2)
    return {"nsim": nsim, "B": B, "coverage": float(np.mean(hits)), "point_sd": float(np.std(sd_pt, ddof=1)),
            "boot_sd": float(np.mean(half) / 1.96)}


def match_control(s, c, cols, k=K_MATCH):
    """k nearest control stars (with replacement) per delta Sct star in standardised ``cols``.

    Returns (matched control rows, owner index into s per matched row)."""
    c = c[np.isfinite(c[cols].to_numpy(float)).all(1)]
    if len(c) < k:
        raise ValueError(f"need at least k={k} usable control stars, got {len(c)}")
    X = c[cols].to_numpy(float)
    Y = s[cols].to_numpy(float)
    if not np.isfinite(Y).all():
        raise ValueError(f"delta Sct stars have non-finite {cols}")
    mu, sd = Y.mean(0), Y.std(0)
    if not (sd > 0).all():
        raise ValueError(f"delta Sct stars have zero spread in {cols}; cannot standardise")
    tree = cKDTree((X - mu) / sd)
    _, nn = tree.query((Y - mu) / sd, k=k)
    nn = np.atleast_2d(nn.T).T
    return c.iloc[nn.ravel()].reset_index(drop=True), np.repeat(np.arange(len(s)), k)


def smd(a, b):
    """Standardised mean difference (mean_a - mean_b) / pooled sd."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var())))


def simulate_excess(e3, e4, f_true, nsim, rng) -> dict:
    """Recovery of an injected additive floor f_true (same units as e3/e4) under the nested model."""
    ok = nested_ok(e3, e4)
    e3, e4 = e3[ok], e4[ok]
    sd = np.sqrt(e3**2 - e4**2 + f_true**2)
    rec = np.array([excess_sd(rng.normal(0, sd), e3, e4) for _ in range(nsim)])
    return {"f_true": float(f_true), "median": float(np.median(rec)), "p16": float(np.percentile(rec, 16)),
            "p84": float(np.percentile(rec, 84))}


# ---------------------------------------------------------------- metallicity

def feh_checks(s) -> dict:
    l = s[s.feh.notna() & s.mh_gspphot.notna()].copy()
    l["d"] = l.mh_gspphot - l.feh
    l["logp"] = np.log10(l.period_h)
    corr = {}
    for col in ("bp_rp", "ebv", "logp", "g_mag", "teff", "feh"):
        x = l[[col, "d"]].dropna()
        r, p = spearmanr(x[col], x.d)
        corr[col] = {"rho": float(r), "p": float(p), "n": int(len(x))}
    # reliability (attenuation) ratios lambda = var(true) / var(observed)
    lam = l[l.feh.between(-1, 0.6) & l.mh_gspphot.between(FEH_LO, FEH_HI)]
    e2 = float(np.nanmean(l.feh_err**2))
    v_l = float(np.var(l.feh, ddof=1))
    lam_lamost = (v_l - e2) / v_l
    xp = l.mh_gspphot.clip(FEH_LO, FEH_HI)
    lam_xp = float(np.cov(xp, l.feh)[0, 1] / np.var(xp, ddof=1))
    # the P-L-Z fit estimates beta jointly with the period slope, so what attenuates it is the abundance variance
    # left after regressing on log P (unweighted here; the fit's own weighting is not reproduced)
    res = lambda y: y - np.polyval(np.polyfit(l.logp, y, 1), l.logp)
    v_lc = float(np.var(res(l.feh), ddof=2))
    rxp, rl = res(xp.to_numpy(float)), res(l.feh.to_numpy(float))
    return {"n": int(len(l)), "corr": corr, "lamost_err_rms": float(np.sqrt(e2)), "lamost_sd": float(np.sqrt(v_l)),
            "lambda_lamost": float(lam_lamost), "lambda_xp_calib": lam_xp, "n_clip": int(len(lam)),
            "lamost_sd_cond": float(np.sqrt(v_lc)), "lambda_lamost_cond": float((v_lc - e2) / v_lc),
            "lambda_xp_calib_cond": float(np.cov(rxp, rl)[0, 1] / np.var(rxp, ddof=1))}


# ---------------------------------------------------------------- main

def main(B=400):
    if B < 2:
        raise ValueError(f"need at least 2 bootstrap draws, got B={B}")
    rng = np.random.default_rng(SEED)
    d, s, both = build_full()
    m3 = pd.read_parquet(RESULTS / "dr3_match_tablea1.parquet")[["name", "dG_next"]]
    s = s.merge(m3, on="name", how="left")
    out = {"B": B, "equiv_margin": EQUIV}

    # paired DR4 - DR3
    md, plx, st = ml_inputs(d, s, both)
    full = paired_fit(md, plx)
    if not all(fit_ok(f) for f in full.values()):
        raise RuntimeError("full-sample ML fit did not converge")
    x0 = full["DR3"]["theta"]
    point = {"dM0": full["DR4"]["M0"] - full["DR3"]["M0"], "dalpha": full["DR4"]["alpha"] - full["DR3"]["alpha"],
             "ds": full["DR4"]["s"] - full["DR3"]["s"]}
    n = len(st)
    schemes = {"star": [rng.integers(0, n, n) for _ in range(B)]}
    for ns in NSIDES:
        g = healpix_groups(st.ra, st.dec, ns)
        schemes[f"hpx{ns}"] = [block_draw(g, rng) for _ in range(B)]
        out[f"n_pix_nside{ns}"] = int(len(np.unique(g)))
    out["paired"] = {"n": n, "bands": md.bands,
                     "ml_Ks": {r: float(full[r]["M0"][md.bands.index("Ks")]) for r in ("DR3", "DR4")}}
    fp = data_fingerprint(md, plx) + estimator_fingerprint()
    cpath = BOOT_CACHE.with_name(f"{BOOT_CACHE.stem}_B{B}.npz")
    cache = cached_boot(schemes, fp, path=cpath)
    for lab, draws in schemes.items():
        boot = cache.get(lab)
        if boot is None or n_finite_rows(boot) < 2:            # a cached scheme without 2 valid draws is a miss
            boot = paired_bootstrap(md, plx, draws, x0)
        if n_finite_rows(boot) < 2:                             # validate before saving or summarising
            raise RuntimeError(f"{lab}: fewer than 2 converged bootstrap draws")
        save_boot(schemes, fp, lab, boot, path=cpath)
        out["paired"][lab] = summarize_paired(point, boot, md.bands)
        print(lab, "valid", out["paired"][lab]["n_valid"], {b: round(v["dM0_sd"], 4) for b, v in
                                                            out["paired"][lab].items() if isinstance(v, dict)},
              flush=True)

    # common-mode residual tau
    out["tau"] = {}
    for rel in ("DR3", "DR4"):
        base, tau, tf = fit_common_mode(md, *plx[rel], x0=x0)
        j = md.bands.index("Ks")
        out["tau"][rel] = {"tau": float(np.exp(tau["tail"]["log_tau"])), "dlnL": float(base["nll"] - tau["nll"]),
                           "s_Ks_base": float(base["s"][j]), "s_Ks_tau": float(tau["s"][j]),
                           "s_mean_base": float(base["s"][:-1].mean()), "s_mean_tau": float(tau["s"][:-1].mean()),
                           "M0_Ks_base": float(base["M0"][j]), "M0_Ks_tau": float(tau["M0"][j]),
                           "dM0_absmax": float(np.abs(tau["M0"] - base["M0"]).max()),
                           "tau_joint": float(np.exp(tf["tail"]["log_tau"])),
                           "joint_converged": int(tf["n_joint_converged"]), "joint_is_nested": bool(tf["joint_is_nested"]),
                           "f_joint_uas": float(1e3 * np.exp(tf["tail"]["log_f"])),
                           "dlnL_joint": float(base["nll"] - tf["nll"]), "M0": tau["M0"].tolist(),
                           "alpha": tau["alpha"].tolist(), "s": tau["s"].tolist(), "s_base": base["s"].tolist(),
                           "M0_base": base["M0"].tolist(), "alpha_base": base["alpha"].tolist()}
    t = out["tau"]
    out["tau"]["dM0_Ks_dr43"] = t["DR4"]["M0_Ks_tau"] - t["DR3"]["M0_Ks_tau"]
    out["tau"]["dM0_absmax_dr43"] = float(np.abs(np.array(t["DR4"]["M0"]) - np.array(t["DR3"]["M0"])).max())
    out["tau"]["dalpha_Ks_dr43"] = t["DR4"]["alpha"][j] - t["DR3"]["alpha"][j]
    out["tau"]["dalpha_Ks_dr43_base"] = t["DR4"]["alpha_base"][j] - t["DR3"]["alpha_base"][j]
    out["tau"]["s_absmax_dr43"] = float(np.abs(np.array(t["DR4"]["s"]) - np.array(t["DR3"]["s"]))[:-1].max())
    d43_base = np.array(t["DR4"]["M0_base"]) - np.array(t["DR3"]["M0_base"])
    d43_tau = np.array(t["DR4"]["M0"]) - np.array(t["DR3"]["M0"])
    out["tau"]["dM0_dr43_base"], out["tau"]["dM0_dr43_tau"] = d43_base.tolist(), d43_tau.tolist()
    out["tau"]["dM0_dr43_change_absmax"] = float(np.abs(d43_tau - d43_base).max())
    out["tau"]["dM0_dr43_change_band"] = md.bands[int(np.argmax(np.abs(d43_tau - d43_base)))]
    ji = md.bands.index("i")
    out["tau"]["dM0_i_dr43_base"], out["tau"]["dM0_i_dr43_tau"] = float(d43_base[ji]), float(d43_tau[ji])
    print("tau", {r: (round(t[r]["tau"], 3), round(t[r]["dlnL"], 1)) for r in ("DR3", "DR4")}, flush=True)

    # Wesenheit
    rws = {"ccm": wesenheit_rw(), "cv18": wesenheit_rw(table=CV18)}
    out["wesenheit"] = wesenheit_refit(d, s, both, rws)
    print("wesenheit", out["wesenheit"], flush=True)

    # cross-match ambiguity
    amb = both & (s.n_cand > 1).to_numpy()
    sa = s[amb]
    md2, plx2, _ = ml_inputs(d, s, both & ~amb)
    f2 = paired_fit(md2, plx2, x0)
    if not all(fit_ok(f) for f in f2.values()):
        raise RuntimeError("cross-match refit did not converge")
    j = md2.bands.index("Ks")
    out["xmatch"] = {"n_amb": int(amb.sum()), "dG_next_min": float(sa.dG_next.min()) if len(sa) else None,
                     "dG_next_med": float(sa.dG_next.median()) if len(sa) else None,
                     "n_dG_lt2": int((sa.dG_next < 2).sum()), "n_kept": int((both & ~amb).sum()),
                     "n_cand_ge3": int((sa.n_cand > 2).sum()),
                     "dM0_Ks_dr4": float(f2["DR4"]["M0"][j] - full["DR4"]["M0"][j]),
                     "dM0_absmax_dr4": float(np.abs(f2["DR4"]["M0"] - full["DR4"]["M0"]).max()),
                     "dM0_absmax_dr3": float(np.abs(f2["DR3"]["M0"] - full["DR3"]["M0"]).max()),
                     "dM0_Ks_dr43": float(f2["DR4"]["M0"][j] - f2["DR3"]["M0"][j])}
    print("xmatch", out["xmatch"], flush=True)

    # excess estimator
    from exp1_pulls import load_control
    sb = s[both].reset_index(drop=True)
    c = load_control()
    clean = lambda x: x[(x.ruwe4 < RUWE) & (x.ruwe3 < RUWE) & x.astrometric_params.isin([31, 95])]
    cm = c[c.bp_rp.between(sb.bp_rp.quantile(0.02), sb.bp_rp.quantile(0.98))].reset_index(drop=True)
    Be = 4 * B
    ex = {}
    for lab, df in (("dsct_all", sb), ("dsct_clean", clean(sb)), ("dsct_bright", sb[sb.g_mag < G_BRIGHT]),
                    ("ctrl_all", cm), ("ctrl_clean", clean(cm)), ("ctrl_bright", cm[cm.g_mag < G_BRIGHT])):
        ex[lab] = boot_excess(df.reset_index(drop=True), Be, rng, keep_vals=True)
    ex["all_diff"] = diff_interval(ex["dsct_all"], ex["ctrl_all"])
    ctrl_bright_vals = ex["ctrl_bright"]["_vals"]
    for v in list(ex.values()):
        v.pop("_vals", None)
    g8 = healpix_groups(sb.ra, sb.dec, 8)
    ex["dsct_all_hpx8"] = boot_excess(sb, Be, rng, groups=g8)
    # matched control: k nearest in (G, BP-RP) and in (G, BP-RP, ecliptic latitude); bootstrap over dSct stars
    sb["ecl_lat"] = sb.ecl_lat.astype(float)
    # match only pulsators inside the control catalogue's magnitude range (it starts at G = gmin): brighter
    # pulsators would necessarily get fainter matches, and the excess varies with G
    gmin, gmax = float(c.g_mag.min()), float(c.g_mag.max())
    ok = lambda x: x[nested_ok(x.e3.to_numpy(), x.e4.to_numpy())].reset_index(drop=True)   # estimator's rows
    sm = ok(sb[sb.g_mag.between(gmin, gmax)])
    bal = ["g_mag", "bp_rp", "e3", "e4"]                       # balance also reported for the formal errors
    for lab, cols in (("ctrl_match_gc", ["g_mag", "bp_rp"]), ("ctrl_match_gce", ["g_mag", "bp_rp", "ecl_lat"])):
        r = boot_matched(sm, c, cols, B, rng)
        mc = r.pop("_mc")
        ks = list(dict.fromkeys(cols + bal))
        ex[lab] = {**r, "n_dsct": int(len(sm)), "n_excluded_bright": int((sb.g_mag < gmin).sum()),
                   "n_excluded_faint": int((sb.g_mag > gmax).sum()), "g_min_ctrl": gmin, "g_max_ctrl": gmax,
                   "n_not_nested": int((~nested_ok(sb.e3.to_numpy(), sb.e4.to_numpy())).sum()),
                   "smd_before": {k: smd(sm[k], ok(cm)[k].dropna()) for k in ks},
                   "smd_after": {k: smd(sm[k], mc[k]) for k in ks}}
    ex["match_coverage"] = matched_coverage(400, 200, rng)
    sims = [simulate_excess(sb.e3.to_numpy() * 1e3, sb.e4.to_numpy() * 1e3, f, 300, rng) for f in (0, 20, 40, 60)]
    ex["sim"] = sims
    # bright end: compare only over the magnitude range the control catalogue covers (it starts at G = gmin)
    bs = ok(sb[(sb.g_mag < G_BRIGHT) & (sb.g_mag >= gmin)])
    ex["dsct_bright_shared"] = boot_excess(bs, Be, rng, keep_vals=True)
    ex["dsct_bright_shared"]["n_excluded"] = int((sb.g_mag < gmin).sum())
    ex["dsct_bright_shared"]["g_min_ctrl"] = gmin
    ex["bright_diff"] = diff_interval(ex["dsct_bright_shared"], {**ex["ctrl_bright"], "_vals": ctrl_bright_vals})
    ex["dsct_bright_shared"].pop("_vals")
    r = boot_matched(bs, c[c.g_mag < G_BRIGHT], ["g_mag", "bp_rp"], B, rng)   # controls inside the cut too
    mc = r.pop("_mc")
    cb = ok(cm[cm.g_mag < G_BRIGHT])
    ex["bright_match"] = {**r, "smd_before": {k: smd(bs[k], cb[k].dropna()) for k in ("g_mag", "bp_rp")},
                          "smd_after": {k: smd(bs[k], mc[k]) for k in ("g_mag", "bp_rp")}}
    out["excess"] = ex
    print("excess", {k: (v.get("exc", v.get("diff")), v.get("lo95"), v.get("hi95")) for k, v in ex.items()
                     if isinstance(v, dict)},
          flush=True)
    print("sim", sims, flush=True)

    out["feh"] = feh_checks(sb)
    print("feh", out["feh"], flush=True)

    path = RESULTS / "exp4_review.json"
    import tempfile
    text = json.dumps(out, indent=1, default=float, allow_nan=False)   # serialise (no NaN) before replacing
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem + ".", suffix=".tmp.json")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)                               # atomic: a failed run keeps the previous results
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise
    print("wrote", path)
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
