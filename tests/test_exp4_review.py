import exp4_review as ex
import model
import numpy as np
import pandas as pd
import pytest
from ml_fit import LN10_5, MLData, make_mldata, negloglike
from scipy.stats import multivariate_normal


def _sim(n=300, bands=("g", "r", "J", "Ks"), seed=0, tau=0.0):
    d, truth = model.simulate(n_stars=n, bands=bands, seed=seed, frac_missing=0.0)
    if tau:
        c = np.random.default_rng(seed + 100).normal(0, tau, len(d.stars))
        d = model.PLData(d.stars, d.obs.assign(mag=d.obs.mag + c[d.obs.star]), d.bands)
    md = make_mldata(d.stars, d.obs, d.bands)
    return d, md, d.stars.plx.to_numpy(), d.stars.plx_err.to_numpy(), truth


def test_free_ebv_matches_dense_gaussian_marginal():
    _, md, plx, err, _ = _sim(n=5, seed=1)
    nb = len(md.bands)
    theta = np.concatenate([np.full(nb, 1.0), np.full(nb, -3.0), np.log(np.full(nb, 0.15))])
    s = np.exp(theta[2 * nb:])
    mu0 = 10 - 5 * np.log10(plx)
    smu2 = (LN10_5 * err / plx) ** 2
    ref = 0.0
    for i in range(len(plx)):
        k = md.star == i
        b = md.band[k]
        y = md.mag[k] - theta[b] - theta[nb + b] * md.logp[i] - md.ebv[i] * md.R[b] - mu0[i]
        X = np.c_[np.ones(k.sum()), md.R[b]]
        cov = np.diag(md.mag_err[k] ** 2 + s[b] ** 2) + X @ np.diag([smu2[i], md.ebv_err[i] ** 2]) @ X.T
        ref -= multivariate_normal(np.zeros(k.sum()), cov).logpdf(y)
    const = 0.5 * np.log(2 * np.pi) * len(md.mag)                  # negloglike drops the 2 pi terms
    assert negloglike(theta, md, plx, err, inflate=False, free_ebv=True) + const == pytest.approx(ref, rel=1e-9)


def test_free_ebv_reduces_to_fixed_ebv_for_tiny_ebv_errors():
    _, md, plx, err, _ = _sim(n=50, seed=2)
    nb = len(md.bands)
    theta = np.concatenate([np.full(nb, 1.0), np.full(nb, -3.0), np.log(np.full(nb, 0.15))])
    tiny = MLData(md.star, md.band, md.mag, md.mag_err, md.logp, md.ebv, md.R, md.bands, np.full(len(md.logp), 1e-4))
    a = negloglike(theta, tiny, plx, err, inflate=False, free_ebv=True)
    assert a == pytest.approx(negloglike(theta, md, plx, err, inflate=False), rel=1e-4)
    with pytest.raises(ValueError, match="ebv_err"):
        negloglike(theta, MLData(*[getattr(md, f) for f in ("star", "band", "mag", "mag_err", "logp", "ebv", "R",
                                                              "bands")]), plx, err, inflate=False, free_ebv=True)


def test_resample_mldata_repeats_stars():
    _, md, plx, err, _ = _sim(n=30, seed=3)
    idx = np.array([0, 0, 5, 29])
    r = ex.resample_mldata(md, idx)
    assert len(r.logp) == 4 and np.array_equal(np.bincount(r.star), np.bincount(md.star)[idx])
    assert np.allclose(r.mag[r.star == 1], md.mag[md.star == 0]) and np.allclose(r.mag[r.star == 2], md.mag[md.star == 5])
    nb = len(md.bands)
    theta = np.concatenate([np.full(nb, 1.0), np.full(nb, -3.0), np.log(np.full(nb, 0.15))])
    one = lambda i: negloglike(theta, ex.resample_mldata(md, np.array([i])), plx[[i]], err[[i]], False, free_ebv=True)
    assert negloglike(theta, r, plx[idx], err[idx], False, free_ebv=True) == pytest.approx(sum(one(i) for i in idx))


def test_block_draw_keeps_groups_whole():
    g = np.array([1, 1, 1, 7, 7, 9])

    class Fixed:                                                          # draws groups (by unique index) 0, 0, 2
        def integers(self, lo, hi, n):
            assert (lo, hi, n) == (0, 3, 3)
            return np.array([0, 0, 2])

    idx = ex.block_draw(g, Fixed())
    assert np.array_equal(np.bincount(idx, minlength=6), [2, 2, 2, 0, 0, 1])   # each member once per selection
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx = ex.block_draw(g, rng)
        cnt = np.bincount(idx, minlength=6)
        assert cnt[0] == cnt[1] == cnt[2] and cnt[3] == cnt[4]            # a group's members always move together


def test_common_mode_tau_recovered():
    _, md, plx, err, truth = _sim(n=600, seed=4, tau=0.2)
    base, tau, _ = ex.fit_common_mode(md, plx, err)
    assert np.exp(tau["tail"]["log_tau"]) == pytest.approx(0.2, abs=0.03)
    assert base["nll"] - tau["nll"] > 20
    assert np.allclose(tau["s"], truth["sigma_int"], atol=0.04)
    assert np.all(base["s"] > tau["s"])                                  # independent-band model absorbs tau into s


def test_wesenheit_rw_tables():
    assert ex.wesenheit_rw(table=ex.CV18) == pytest.approx(2.740 - 1.90 * 1.339)
    rg, rbp, rrp = model.ext_coeff(["G", "BP", "RP"])
    assert ex.wesenheit_rw() == pytest.approx(rg - 1.90 * (rbp - rrp))


def test_match_control_and_smd():
    rng = np.random.default_rng(5)
    s = pd.DataFrame({"g_mag": rng.uniform(11, 15, 50), "bp_rp": rng.uniform(0.3, 0.8, 50)})
    c = pd.DataFrame({"g_mag": rng.uniform(9, 17, 5000), "bp_rp": rng.uniform(0, 2, 5000)})
    c.loc[0, "bp_rp"] = np.nan
    mc, owner = ex.match_control(s, c, ["g_mag", "bp_rp"], k=3)
    assert len(mc) == 150 and np.array_equal(owner, np.repeat(np.arange(50), 3)) and mc.bp_rp.notna().all()
    assert abs(ex.smd(s.g_mag, mc.g_mag)) < 0.05 < abs(ex.smd(s.bp_rp, c.bp_rp.dropna()))
    assert ex.smd([1, 2, 3], [1, 2, 3]) == 0.0


def test_simulate_excess_recovers_floor():
    rng = np.random.default_rng(6)
    e3 = rng.uniform(20, 60, 800)
    e4 = 0.6 * e3
    r = ex.simulate_excess(e3, e4, 30.0, 60, rng)
    assert r["median"] == pytest.approx(30.0, abs=2.0) and r["p16"] < 30 < r["p84"]


def test_summarize_paired_centres_deviations():
    rng = np.random.default_rng(7)
    boot = np.c_[rng.normal(0.01, 0.005, 2000), rng.normal(0.1, 0.03, 2000), rng.normal(0.05, 0.01, 2000)]
    point = {"dM0": np.array([0.01]), "dalpha": np.array([0.1]), "ds": np.array([0.05])}
    out = ex.summarize_paired(point, boot, ["Ks"])["Ks"]
    assert out["dM0"] == 0.01 and out["dM0_sd"] == pytest.approx(0.005, rel=0.1)
    assert out["dM0_dev2.5"] == pytest.approx(-1.96 * 0.005, abs=0.001) and out["dalpha_dev97.5"] > 0


def test_summarize_paired_drops_failed_draws():
    rng = np.random.default_rng(8)
    boot = np.c_[rng.normal(0.0, 0.005, 100), rng.normal(0, 0.03, 100), rng.normal(0, 0.01, 100)]
    boot[:7] = np.nan                                                    # failed fits
    point = {"dM0": np.array([0.0]), "dalpha": np.array([0.0]), "ds": np.array([0.0])}
    out = ex.summarize_paired(point, boot, ["Ks"])
    assert out["n_valid"] == 93 and np.isfinite(out["Ks"]["dM0_sd"])


def test_fit_ok_rejects_unconverged_or_nonfinite():
    good = {"success": True, "nll": 1.0, "theta": np.zeros(3)}
    assert ex.fit_ok(good)
    assert not ex.fit_ok({**good, "success": False}) and not ex.fit_ok({**good, "nll": np.nan})
    assert not ex.fit_ok({**good, "theta": np.array([0.0, np.inf])})


def test_joint_common_mode_fit_never_worse_than_tau_only():
    _, md, plx, err, _ = _sim(n=300, seed=9, tau=0.15)
    _, tau, both = ex.fit_common_mode(md, plx, err)
    assert both["nll"] <= tau["nll"] and both["n_joint_converged"] >= 1
    if both["joint_is_nested"]:                                           # the nested winner reports a zero floor
        assert np.exp(both["tail"]["log_f"]) == 0.0 and both["nll"] == tau["nll"]


def test_refit_until_ok_restarts_from_own_solution():
    calls = []

    def call(x, t):
        calls.append((np.asarray(x).copy(), list(t)))
        k = len(calls)
        return {"success": k >= 3, "nll": 10.0 - k, "theta": np.r_[np.full(3, float(k)), [0.5 * k]]}

    f = ex.refit_until_ok(call, 3, np.zeros(3), [0.0])
    assert f["success"] and len(calls) == 3
    assert np.allclose(calls[1][0], 1.0) and calls[1][1] == [0.5]          # restart uses the previous theta
    calls.clear()
    assert not ex.refit_until_ok(lambda x, t: call(x, t) | {"success": False}, 3, np.zeros(3), [0.0], tries=2)["success"]
    assert len(calls) == 2


def test_boot_cache_roundtrip_and_key(tmp_path):
    path = tmp_path / "c.npz"
    schemes = {"star": [np.array([0, 1, 1]), np.array([2, 2, 0])], "hpx4": [np.array([1, 2, 0])]}
    boot = np.arange(6.0).reshape(2, 3)
    ex.save_boot(schemes, b"data", "star", boot, path=path)
    assert np.array_equal(ex.cached_boot(schemes, b"data", path=path)["star"], boot)
    assert "hpx4" not in ex.cached_boot(schemes, b"data", path=path)
    assert ex.cached_boot(schemes, b"other", path=path) == {}                   # different data -> no reuse
    changed = {"star": [np.array([0, 1, 2]), np.array([2, 2, 0])]}
    assert ex.cached_boot(changed, b"data", path=path) == {}                    # different draws -> no reuse


def test_data_fingerprint_tracks_star_and_band_assignment():
    _, md, plx, err, _ = _sim(n=20, seed=11)
    p = {"DR3": (plx, err), "DR4": (plx, err)}
    fp = ex.data_fingerprint(md, p)
    assert ex.data_fingerprint(md, dict(reversed(list(p.items())))) == fp           # key order irrelevant
    swapped = md.star.copy()
    swapped[[0, -1]] = swapped[[-1, 0]]
    other = MLData(swapped, md.band, md.mag, md.mag_err, md.logp, md.ebv, md.R, md.bands, md.ebv_err)
    assert ex.data_fingerprint(other, p) != fp
    band = MLData(md.star, (md.band + 1) % len(md.bands), md.mag, md.mag_err, md.logp, md.ebv, md.R, md.bands,
                  md.ebv_err)
    assert ex.data_fingerprint(band, p) != fp


def test_boot_matched_and_diff_interval():
    rng = np.random.default_rng(10)
    def cat(n, f):
        e3 = rng.uniform(0.02, 0.06, n)
        e4 = 0.6 * e3
        return pd.DataFrame({"g_mag": rng.uniform(11, 15, n), "bp_rp": rng.uniform(0.3, 0.8, n), "e3": e3, "e4": e4,
                             "diff": rng.normal(0, np.sqrt(e3**2 - e4**2 + f**2)), "source_id": np.arange(n)})
    s, c = cat(300, 0.02), cat(3000, 0.02)
    r = ex.boot_matched(s, c, ["g_mag", "bp_rp"], 40, rng)
    assert r["lo95"] <= r["exc"] <= r["hi95"] and r["diff_lo95"] < 0 < r["diff_hi95"]
    a = ex.boot_excess(s, 50, rng, keep_vals=True)
    b = ex.boot_excess(c, 50, rng, keep_vals=True)
    dd = ex.diff_interval(a, b)
    assert dd["lo95"] < dd["diff"] < dd["hi95"]


def test_boot_matched_distinct_neighbours_and_coverage():
    rng = np.random.default_rng(12)
    r = ex.matched_coverage(30, 60, rng, n_s=200, n_c=2000)
    assert r["nsim"] == 30 and 0.8 <= r["coverage"] <= 1.0
    assert 0.5 < r["boot_sd"] / r["point_sd"] < 2.0


def test_estimator_fingerprint_is_stable():
    assert ex.estimator_fingerprint() == ex.estimator_fingerprint() and b"def negloglike" in ex.estimator_fingerprint()
    assert b"Gaussian prior" not in ex.estimator_fingerprint()             # docstrings excluded


def test_boot_cache_ignores_corrupt_file_and_writes_atomically(tmp_path):
    path = tmp_path / "c.npz"
    path.write_bytes(b"not a zip archive")
    schemes = {"star": [np.array([0, 1])]}
    assert ex.cached_boot(schemes, b"d", path=path) == {}
    ex.save_boot(schemes, b"d", "star", np.ones((1, 2)), path=path)
    assert "star" in ex.cached_boot(schemes, b"d", path=path) and not list(tmp_path.glob("*.tmp*"))


def test_summarize_paired_rejects_too_few_draws():
    boot = np.full((5, 3), np.nan)
    boot[0] = 0.0
    point = {"dM0": np.array([0.0]), "dalpha": np.array([0.0]), "ds": np.array([0.0])}
    with pytest.raises(ValueError, match="at least 2"):
        ex.summarize_paired(point, boot, ["Ks"])
    assert ex.n_finite_rows(boot) == 1


def test_match_control_needs_k_controls_and_small_draws_are_skipped():
    rng = np.random.default_rng(3)
    s = ex._sim_catalog(rng, 20, 12, 13)
    with pytest.raises(ValueError, match="at least k=3"):
        ex.match_control(s, ex._sim_catalog(rng, 2, 12, 13, start=10**6), ["g_mag", "bp_rp"])
    c = ex._sim_catalog(rng, 3, 12, 13, start=10**6)                     # exactly k: a repeat leaves < k distinct
    r = ex.boot_matched(s, c, ["g_mag", "bp_rp"], 60, rng)
    assert 2 <= r["n_valid_draws"] < 60 and np.isfinite([r["lo95"], r["diff_hi95"]]).all()


def test_boot_matched_skips_draws_that_repeat_one_pulsator():
    rng = np.random.default_rng(5)
    s, c = ex._sim_catalog(rng, 3, 12, 13), ex._sim_catalog(rng, 200, 11, 14, start=10**6)
    with pytest.raises(ValueError, match="zero spread"):
        ex.match_control(s.iloc[[0, 0, 0]].reset_index(drop=True), c, ["g_mag", "bp_rp"])

    class Repeat:                                                         # every other draw repeats pulsator 0
        def __init__(self):
            self.i, self.g = 0, np.random.default_rng(0)

        def integers(self, lo, hi, n):
            self.i += 1
            if n == 3 and self.i % 4 == 1:
                return np.zeros(3, int)
            return self.g.integers(lo, hi, n)

    r = ex.boot_matched(s, c, ["g_mag", "bp_rp"], 20, Repeat())
    assert r["n_valid_draws"] <= 10 and r["n_valid_draws"] >= 2
