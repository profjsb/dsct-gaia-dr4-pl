import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import pandas as pd
import pytest

import model
from ml_fit import make_mldata, negloglike, sigma_eff
from p2exp import derived_wesenheit, excess_sd, gaia_band_obs, pull_table, robust_sd, subset_plxdata
from summarize_rv_scan import parse_tag, summarize_run


def test_robust_sd_ignores_outliers_and_nan():
    x = np.r_[np.random.default_rng(0).normal(0, 2, 2000), 1e6, np.nan]
    assert robust_sd(x) == pytest.approx(2.0, rel=0.1)
    assert np.isnan(robust_sd([1.0, 2.0]))


def test_excess_sd_zero_when_errors_right_and_positive_when_not():
    rng = np.random.default_rng(1)
    e3, e4 = np.full(20000, 18.0), np.full(20000, 12.0)
    ok = rng.normal(0, np.sqrt(e3**2 - e4**2))
    assert abs(excess_sd(ok, e3, e4)) < 2.0
    bad = rng.normal(0, np.hypot(e3, e4))                       # independent-noise behaviour
    assert excess_sd(bad, e3, e4) == pytest.approx(np.sqrt(e3[0]**2 + e4[0]**2 - (e3[0]**2 - e4[0]**2)), rel=0.1)
    assert excess_sd(ok * 0.5, e3, e4) < 0                      # tighter than expected


def test_excess_sd_unbiased_for_heterogeneous_widths():
    rng = np.random.default_rng(9)
    n = 20000
    e3 = np.where(rng.random(n) < 0.6, np.hypot(10.0, 8.0), np.hypot(40.0, 30.0))   # nested widths 6 and 26.5
    e4 = np.where(e3 < 20, 8.0, 30.0)
    w = np.sqrt(e3**2 - e4**2)
    assert excess_sd(rng.normal(0, w), e3, e4) == pytest.approx(0.0, abs=1.5)           # no floor -> ~0
    assert excess_sd(rng.normal(0, np.hypot(w, 15.0)), e3, e4) == pytest.approx(15.0, abs=1.5)
    # a common offset is not scatter
    d1 = rng.normal(0, np.hypot(w, 15.0))
    assert excess_sd(d1 + 10.0, e3, e4) == pytest.approx(excess_sd(d1, e3, e4), abs=0.3)
    assert excess_sd(np.full(3, 10.0), np.hypot([1.0, 2, 3], 1), np.ones(3)) < 0
    df = pd.DataFrame({"G": 13.0, "e3": e3, "e4": e4, "diff": d1})
    t0 = pull_table(df, "G", [11, 16]).iloc[0]
    t1 = pull_table(df.assign(diff=d1 + 10.0), "G", [11, 16]).iloc[0]
    for c in ("pull_nested", "pull_indep", "pull_rho_m1"):
        assert t1[c] == pytest.approx(t0[c], rel=0.02)
    # invalid rows are skipped, not propagated
    bad = pd.DataFrame({"G": 13.0, "e3": [e3[0], np.nan, e3[0]], "e4": [e4[0], e4[0], np.nan], "diff": [np.nan, 1e3, -1e3]})
    t2 = pull_table(pd.concat([df, bad], ignore_index=True), "G", [11, 16]).iloc[0]
    for c in ("pull_nested", "pull_indep", "pull_rho_m1", "excess"):
        assert t2[c] == pytest.approx(t0[c], rel=0.01)
    assert t2.N == t0.N + 3 and t2.N_used == t0.N_used and t2.pull_se_rel == pytest.approx(t0.pull_se_rel)
    few = pd.DataFrame({"G": 13.0, "e3": [20.0] * 3 + [np.nan] * 997, "e4": 10.0, "diff": 1.0})
    tf = pull_table(few, "G", [11, 16]).iloc[0]
    assert tf.N == 1000 and tf.N_used == 3 and tf.pull_se_rel == pytest.approx(1.17 / np.sqrt(3))
    # the old pooled estimator (robust width^2 - median predicted variance) is biased high here
    d0 = rng.normal(0, w)
    assert robust_sd(d0) ** 2 - np.median(w**2) > 10.0**2


def test_pull_table_bins():
    rng = np.random.default_rng(2)
    n = 4000
    df = pd.DataFrame({"G": rng.uniform(11, 16, n), "e3": 0.02, "e4": 0.012})
    df["diff"] = rng.normal(0, np.sqrt(df.e3**2 - df.e4**2))
    t = pull_table(df, "G", [11, 13, 16])
    assert list(t.N) == [int((df.G < 13).sum()), int((df.G >= 13).sum())]
    assert (abs(t.pull_nested - 1) < 0.1).all()
    assert (abs(t.pull_indep - 0.64) < 0.07).all()
    assert (t.pull_rho_m1 < t.pull_indep).all() and (t.pull_se_rel < 0.05).all()


def test_nested_comparison_skips_rows_without_nested_variance():
    rng = np.random.default_rng(7)
    n = 4000
    df = pd.DataFrame({"G": np.full(n, 13.0), "e3": 0.02, "e4": 0.012})
    df["diff"] = rng.normal(0, np.sqrt(df.e3**2 - df.e4**2))
    ref = pull_table(df, "G", [11, 16]).iloc[0]
    # 10% of rows where DR4's error is not smaller than DR3's: ordinary residuals, no nested variance
    bad = pd.DataFrame({"G": 13.0, "e3": 0.012, "e4": np.r_[np.full(200, 0.012), np.full(200, 0.02)]})
    bad["diff"] = rng.normal(0, np.hypot(bad.e3, bad.e4))
    t = pull_table(pd.concat([df, bad], ignore_index=True), "G", [11, 16]).iloc[0]
    assert t.N == n + 400 and t.N_nested == n
    assert t.pull_nested == pytest.approx(ref.pull_nested) and t.excess == pytest.approx(ref.excess)
    assert abs(t.pull_nested - 1) < 0.1
    both = pd.concat([df, bad], ignore_index=True)
    assert excess_sd(both["diff"], both.e3, both.e4) == pytest.approx(excess_sd(df["diff"], df.e3, df.e4))
    assert np.isnan(excess_sd(bad["diff"], bad.e3, bad.e4))


def test_gaia_band_obs_wesenheit_and_missing():
    s = pd.DataFrame({"g_mag": [12.0, 13.0], "bp_mag": [12.4, np.nan], "rp_mag": [11.7, 12.5]})
    o = gaia_band_obs(s, 0.01)
    wg = o[o.band == "WG"]
    assert len(wg) == 1 and wg.mag.iloc[0] == pytest.approx(12.0 - 1.9 * 0.7)
    assert (o[o.band == "G"].star == [0, 1]).all() and len(o[o.band == "BP"]) == 1


def test_reddening_free_band_has_zero_extinction():
    r = model.ext_coeff(["g", "WG", "Ks"])
    assert r[1] == 0.0 and r[0] > r[2] > 0


def test_subset_plxdata_remaps_and_appends():
    d, _ = model.simulate(n_stars=30, bands=("r", "Ks"), seed=3)
    s = d.stars.copy()
    keep = np.arange(len(s)) % 2 == 0
    extra = pd.DataFrame({"star": np.arange(len(s)), "band": "WG", "mag": 1.0, "mag_err": 0.02})
    p = subset_plxdata(d, s, keep, s.plx.to_numpy(), s.plx_err.to_numpy(), np.zeros(len(s)), obs_extra=extra)
    assert len(p.stars) == keep.sum() and p.bands == ["r", "Ks", "WG"]
    assert p.obs.star.max() == len(p.stars) - 1


def test_model_feh_term_recovered():
    d, truth = model.simulate(n_stars=250, bands=("r", "Ks"), seed=4, plx_bias=0.0)
    rng = np.random.default_rng(4)
    feh = rng.normal(-0.1, 0.3, len(d.stars))
    d.stars["feh"] = feh
    beta = {"r": 0.4, "Ks": -0.4}
    o = d.obs.copy()
    o["mag"] = o.mag + o.band.map(beta) * (feh[o.star] - 0.0)
    d2 = model.PLData(d.stars, o, d.bands)
    idata = model.fit(model.build_model(d2, "parallax", fit_feh=True), draws=300, tune=500, chains=2)
    b = idata.posterior["beta_feh"].mean(("chain", "draw")).values
    assert b[0] == pytest.approx(0.4, abs=0.25) and b[1] == pytest.approx(-0.4, abs=0.25)


def test_parallax_inflation_widens_likelihood_in_model():
    d, _ = model.simulate(n_stars=20, bands=("Ks",), seed=5)
    m1 = model.build_model(d, "parallax")
    m2 = model.build_model(d, "parallax", plx_infl=3.0, plx_floor=0.01)
    pt = m1.initial_point()
    assert m2.compile_logp()(pt) != m1.compile_logp()(pt)


def test_ml_fit_recovers_scatter_and_sigma_eff():
    d, truth = model.simulate(n_stars=400, bands=("r", "J", "Ks"), seed=6)
    md = make_mldata(d.stars, d.obs, d.bands)
    plx, err = d.stars.plx.to_numpy(), d.stars.plx_err.to_numpy()
    from ml_fit import fit_ml

    f = fit_ml(md, plx, err, inflate=False)
    assert f["success"]
    assert np.allclose(f["s"], truth["sigma_int"], atol=0.05)
    assert sigma_eff(0.02, 2.0, 0.03) == pytest.approx(0.05)
    assert np.isfinite(negloglike(f["theta"], md, plx, err, inflate=False))


def test_derived_wesenheit_combines_draws():
    import xarray as xr

    rng = np.random.default_rng(8)
    bands = ["Ks", "G", "BP", "RP"]
    shared = rng.normal(0, 0.05, (2, 500))                      # correlated draws, as from a joint fit
    a = np.stack([rng.normal(-3.3, 0.01, (2, 500)), -3.0 + shared, -2.9 + shared, -3.1 + shared], axis=-1)
    m = np.stack([np.full((2, 500), 1.0), np.full((2, 500), 1.78), np.full((2, 500), 1.92), np.full((2, 500), 1.48)], -1)
    post = xr.Dataset({k: (("chain", "draw", "band"), v) for k, v in (("alpha", a), ("M0", m))})
    w = derived_wesenheit(post, bands)
    assert w["alpha"] == pytest.approx(-3.0 - 1.9 * 0.2, abs=0.01)
    assert w["alpha_sd"] == pytest.approx(0.05 * abs(1 - 1.9 + 1.9), rel=0.1)   # BP - RP cancels the shared part
    assert w["M0"] == pytest.approx(1.78 - 1.9 * 0.44) and w["M0_sd"] == pytest.approx(0.0, abs=1e-12)


def test_rv_scan_summary():
    assert parse_tag("table2_repro_rv3.15.csv") == (3.15, 0.5)
    assert parse_tag("table2_repro_rv3.1_sc2.csv") == (3.1, 2.0)
    assert parse_tag("table2_repro_final.csv") == (3.1, 0.5)
    df = pd.DataFrame({"d_alpha": [0.1, -0.2], "alpha_sd": [0.1, 0.1], "d_M0": [0.02, -0.04], "d_s": [0.01, -0.03]})
    r = summarize_run(df)
    assert r["slope_chi2"] == pytest.approx(5.0) and r["mean_abs_dM0"] == pytest.approx(0.03)
    assert r["mean_dM0"] == pytest.approx(-0.01) and r["max_abs_ds"] == pytest.approx(0.03)


def _posterior_idata(post, dims):
    """InferenceData with a posterior group: ArviZ >= 1 takes a dict of groups, 0.x a ``posterior=`` keyword."""
    import arviz as az

    if int(az.__version__.split(".")[0]) >= 1:
        return az.from_dict({"posterior": post}, dims=dims)
    return az.from_dict(posterior=post, dims=dims)


def test_max_rhat_includes_dplx_when_present():
    rng = np.random.default_rng(10)
    post = {k: rng.normal(0, 1, (4, 500, 2)) for k in ("alpha", "M0", "sigma_int")}
    idata = _posterior_idata(post, dims={k: ["band"] for k in post})
    assert model.max_rhat(idata) < 1.02
    dplx = rng.normal(0, 1, (4, 500)) + np.arange(4)[:, None]       # chains disagree
    idata2 = _posterior_idata({**post, "dplx": dplx}, dims={k: ["band"] for k in post})
    assert model.max_rhat(idata2) > 1.2


def test_excess_sd_reviewer_counterexample_is_positive():
    # robust_sd re-centred after standardising was non-monotone here and gave a negative excess
    d = np.array([-3.0, -2, -1, 1, 10, 11])
    v = np.array([5.5, 4.25, 1.125, 10000, 1, 1])
    e4 = np.full(6, 1.0)
    e3 = np.sqrt(v + e4**2)                                      # nested variance e3^2 - e4^2 = v
    from p2exp import zero_mad
    dc = d - np.median(d)
    f2 = np.linspace(-0.99, 50, 400)
    w = [zero_mad(dc / np.sqrt(v + x)) for x in f2]
    assert np.all(np.diff(w) <= 1e-12)                           # monotone in the floor
    f = excess_sd(d, e3, e4)
    assert zero_mad(dc / np.sqrt(v + np.sign(f) * f**2)) == pytest.approx(1.0, abs=1e-6)
    assert (zero_mad(dc / np.sqrt(v)) >= 1) == (f >= 0) and f > 0


def test_fit_ml_rejects_unmasked_parallaxes():
    from ml_fit import fit_ml

    d, _ = model.simulate(n_stars=40, bands=("r", "Ks"), seed=11)
    keep = np.arange(len(d.stars)) % 2 == 1
    md = make_mldata(d.stars, d.obs, d.bands, keep=keep)
    plx, err = d.stars.plx.to_numpy(), d.stars.plx_err.to_numpy()
    with pytest.raises(ValueError, match="keep mask"):
        fit_ml(md, plx, err, inflate=False)
    assert fit_ml(md, plx[keep], err[keep], inflate=False)["n_star"] == keep.sum()


def test_max_rhat_optional_beta_feh():
    rng = np.random.default_rng(12)
    post = {k: rng.normal(0, 1, (4, 500, 2)) for k in ("alpha", "M0", "sigma_int")}
    beta = rng.normal(0, 1, (4, 500, 2)) + np.arange(4)[:, None, None]     # chains disagree
    idata = _posterior_idata({**post, "beta_feh": beta}, dims={k: ["band"] for k in (*post, "beta_feh")})
    assert model.max_rhat(idata) < 1.02                                    # default set ignores beta_feh
    assert model.max_rhat(idata, optional=("dplx", "beta_feh")) > 1.2      # as exp3_metallicity reports it


def test_fit_ml_custom_kfun_gets_no_default_bounds_or_labels():
    from ml_fit import fit_ml

    d, _ = model.simulate(n_stars=300, bands=("r", "Ks"), seed=13)
    md = make_mldata(d.stars, d.obs, d.bands)
    plx, err = d.stars.plx.to_numpy(), d.stars.plx_err.to_numpy()
    kfun = lambda t, p, s: s * t[1] + 0.0 * t[0]                           # linear k in t[1]; true value 1
    f = fit_ml(md, plx, err, kfun=kfun, tail0=(0.0, 0.8))
    assert "k" not in f and set(f["tail"]) == {"tail0", "tail1"}
    assert f["tail"]["tail1"] > 0.3                                        # old default bound forced it below -2
    g = fit_ml(md, plx, err, kfun=kfun, tail0=(0.0, 0.8), tail_bounds=[(-1, 1), (0.1, 10)], tail_names=["u", "k"])
    assert set(g["tail"]) == {"u", "k"} and 0.1 <= g["tail"]["k"] <= 10
    with pytest.raises(ValueError, match="tail_bounds"):
        fit_ml(md, plx, err, kfun=kfun, tail0=(0.0, 0.8), tail_bounds=[(0, 1)])
    k3 = lambda t, p, s: s * t[2] + 0.0 * (t[0] + t[1])                 # three fixed tail parameters
    fx = fit_ml(md, plx, err, kfun=k3, fix_tail=[0.0, 0.0, 1.0], tail_names=["a", "b", "k"])
    assert fx["tail"] == {"a": 0.0, "b": 0.0, "k": 1.0}
    with pytest.raises(ValueError, match="tail_names"):
        fit_ml(md, plx, err, kfun=k3, fix_tail=[0.0, 0.0, 1.0], tail_names=["a", "b"])
    with pytest.raises(ValueError, match="distinct"):
        fit_ml(md, plx, err, kfun=k3, fix_tail=[0.0, 0.0, 1.0], tail_names=["a", "a", "k"])
    h = fit_ml(md, plx, err, inflate=True)                                 # built-in model keeps k / f_uas
    assert "k" in h and "tail" not in h


def test_load_control_drops_unusable_then_picks_nearest(tmp_path, monkeypatch):
    import exp1_pulls

    base = dict(parallax=1.0, parallax_error=0.02, tentative_parallax_bias=0.0, ruwe=1.0, phot_g_mean_mag=14.0,
                e3=0.03, g3=14.0, nu3=1.5, pc3=np.nan, elat3=30.0, ap3=31)
    rows = [  # source 1: the nearer DR3 match has no parallax, so the farther usable one must win
        dict(base, source_id=1, dr3_source_id=10, angular_distance=0.01, plx3=np.nan),
        dict(base, source_id=1, dr3_source_id=11, angular_distance=0.50, plx3=0.9),
        # source 2: both usable, listed far-first; the nearer one wins regardless of input order
        dict(base, source_id=2, dr3_source_id=21, angular_distance=0.40, plx3=0.8),
        dict(base, source_id=2, dr3_source_id=20, angular_distance=0.05, plx3=0.95),
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "control_dr4_vs_dr3.parquet")
    monkeypatch.setattr(exp1_pulls, "RESULTS", tmp_path)
    c = exp1_pulls.load_control()
    assert dict(zip(c.source_id, c.dr3_source_id)) == {1: 11, 2: 20}
