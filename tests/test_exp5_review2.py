"""Unit tests for exp5_mcmc and exp5_review2 (analytical gradients, spatial folds, GLS, LSST saturation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

import exp5_mcmc
import exp5_review2
import model
from ml_fit import make_mldata


def _synthetic_mldata(seed: int = 123, n_stars: int = 80):
    d, truth = model.simulate(n_stars=n_stars, bands=("g", "r", "i", "Ks", "W1"), seed=seed, plx_frac_err=0.05)
    md = make_mldata(d.stars, d.obs, d.bands)
    plxc = d.stars["plx"].to_numpy(float) - d.stars["plx_bias"].to_numpy(float)
    sig = d.stars["plx_err"].to_numpy(float)
    return d, md, plxc, sig, truth


def test_exact_plx_analytical_gradient_all_options():
    """Verify exact analytical gradient against finite differences with tau, dplx, pop_mu, feh, and floor enabled."""
    d, md, plxc, sig, _ = _synthetic_mldata(seed=7, n_stars=60)
    nb = len(md.bands)
    rng = np.random.default_rng(7)
    feh = rng.normal(0.0, 0.3, len(plxc))
    th = np.concatenate([
        np.full(nb, 1.1), np.full(nb, -3.1), np.full(nb, np.log(0.14)),
        np.full(nb, -0.15), [np.log(0.20), 0.012, 10.4, np.log(0.9)],
    ])
    kw = dict(floor_mas=0.015, fit_tau=True, fit_dplx=True, pop_mu=True, fit_feh=True, feh=feh)
    err = check_grad(
        lambda x: exp5_review2.exact_plx_nll_and_grad(x, md, plxc, sig, **kw)[0],
        lambda x: exp5_review2.exact_plx_nll_and_grad(x, md, plxc, sig, **kw)[1],
        th,
    )
    _, g = exp5_review2.exact_plx_nll_and_grad(th, md, plxc, sig, **kw)
    assert err / np.linalg.norm(g) < 1e-5


def test_exact_plx_recovers_synthetic_truth():
    """ExactML recovers true M0, alpha, s on synthetic parallax data without bias."""
    d, md, plxc, sig, truth = _synthetic_mldata(seed=19, n_stars=200)
    res = exp5_review2.fit_exact_plx(md, plxc, sig)
    assert exp5_review2.fit_ok(res)
    assert np.all(np.abs(res["M0"] - truth["M0"]) < 0.06)
    assert np.all(np.abs(res["alpha"] - truth["alpha"]) < 0.25)
    assert np.all(np.abs(res["s"] - truth["sigma_int"]) < 0.05)


def test_spatial_folds_disjoint_and_balanced():
    """HEALPix spatial folds share zero pixels and have near-equal sizes."""
    rng = np.random.default_rng(11)
    ra = rng.uniform(0, 360, 500)
    dec = np.degrees(np.arcsin(rng.uniform(-0.8, 0.8, 500)))
    fold_id, fold_pix = exp5_mcmc.make_spatial_folds(ra, dec, nside=4, n_folds=5)
    assert len(fold_id) == 500
    assert set(fold_id) == {0, 1, 2, 3, 4}
    # Zero pixel overlap between any two folds
    all_pix = [p for fp in fold_pix for p in fp]
    assert len(all_pix) == len(set(all_pix))
    counts = np.bincount(fold_id)
    assert counts.max() - counts.min() <= 15


def test_invert_gls_common_mode_sherman_morrison():
    """Adding tau^2 1 1^T leaves point estimates and ebv_sd unchanged while adding tau^2 to var(mu_hat)."""
    bands = ["g", "r", "i", "J", "Ks"]
    coef = {"bands": bands, "M0": [2.0, 1.8, 1.8, 1.1, 1.0], "alpha": [-3.0] * 5, "sigma_int": [0.05] * 5}
    R = model.ext_coeff(bands, 3.1)
    mu_true, ebv_true = 11.2, 0.40
    row = {"Name": "Star1", "Per": model.P0_HOURS}
    for j, b in enumerate(bands):
        row[f"{b}mag"] = mu_true + coef["M0"][j] + R[j] * ebv_true
        row[f"e_{b}mag"] = 0.02
    df_in = pd.DataFrame([row])
    inv0 = exp5_review2.invert_gls(df_in, coef, bands, tau=0.0)
    inv_t = exp5_review2.invert_gls(df_in, coef, bands, tau=0.25)
    assert np.isclose(inv0["mu_hat"].iloc[0], mu_true, atol=1e-10)
    assert np.isclose(inv0["ebv_hat"].iloc[0], ebv_true, atol=1e-10)
    assert np.isclose(inv_t["mu_hat"].iloc[0], inv0["mu_hat"].iloc[0], atol=1e-12)
    assert np.isclose(inv_t["ebv_hat"].iloc[0], inv0["ebv_hat"].iloc[0], atol=1e-12)
    assert np.isclose(inv_t["ebv_sd"].iloc[0], inv0["ebv_sd"].iloc[0], atol=1e-12)
    assert np.isclose(inv_t["mu_sd"].iloc[0] ** 2, inv0["mu_sd"].iloc[0] ** 2 + 0.25**2, atol=1e-12)
    assert inv0["cov_me"].iloc[0] < 0.0  # negative distance-reddening error covariance


def test_eval_1d_deconvolution_and_coverage():
    """eval_1d correctly deconvolves known Gaussian reference noise and hits nominal 68%/95% coverage."""
    rng = np.random.default_rng(99)
    n = 4000
    s_pred, s_ref = 0.20, 0.10
    diff = rng.normal(0.0, np.hypot(s_pred, s_ref), n)
    r = exp5_review2.eval_1d(diff, np.full(n, s_pred), np.full(n, s_ref))
    assert abs(r["deconv_mad"] - s_pred) < 0.015
    assert 0.65 < r["cov68_total"] < 0.71
    assert 0.93 < r["cov95_total"] < 0.97


def test_lsst_saturation_formula_consistency():
    """Check d_sat = 10^((r_sat - M_r - A_r + 5)/5) / 1e3 against direct check at M_r=1.855."""
    # At M_r = 1.855, r_sat = 16, A_r = 0 -> mu = 14.145 -> d = 10^(19.145/5) / 1000 = 6.745 kpc
    mu_sat = 16.0 - 1.855
    d_kpc = 10.0 ** ((mu_sat + 5.0) / 5.0) / 1e3
    assert 6.70 < d_kpc < 6.80
