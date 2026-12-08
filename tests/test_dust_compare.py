import numpy as np
import pandas as pd

import dust_compare as dc


def _inputs():
    a1 = pd.DataFrame({"Name": ["TMTSJ1", "TMTSJ2", "TMTSJ3"], "E(B-V)": [0.1, 0.3, 0.5],
                       "e_E(B-V)": [0.01, 0.02, 0.03], "MOD": [10.0, 5.0, 10.0]})
    dr4 = pd.DataFrame({"name": ["TMTS J1", "TMTSJ2", "TMTSJ4"], "l": [10.0, 20.0, 30.0], "b": [1.0, 2.0, 3.0],
                        "parallax": [0.98, 10.0, 1.0], "parallax_error": [0.05, 0.1, 0.1],
                        "tentative_parallax_bias": [-0.02, 0.0, 0.0],
                        "ebpminrp": [dc.EBPRP_PER_EBV * 0.2, np.nan, 0.1]})
    return a1, dr4


def test_build_targets_matches_and_bias_corrects():
    t = dc.build_targets(*_inputs())
    assert list(t.name) == ["TMTSJ1", "TMTSJ2"]            # inner join, names normalised
    assert np.allclose(t.d_dr3, [1000.0, 100.0])           # mu 10 -> 1 kpc, mu 5 -> 100 pc
    assert np.allclose(t.d_dr4, [1000.0, 100.0])           # (0.98 - (-0.02)) mas -> 1 kpc
    assert (t.d_dr4_lo < t.d_dr4).all() and (t.d_dr4_hi > t.d_dr4).all()
    assert np.isclose(t.poe_dr4[0], 20.0)
    assert np.isclose(t.ebv_gsp[0], 0.2) and np.isnan(t.ebv_gsp[1])


def test_build_targets_drops_nonpositive_parallax():
    a1, dr4 = _inputs()
    dr4.loc[0, "parallax"] = -0.5
    assert list(dc.build_targets(a1, dr4).name) == ["TMTSJ2"]


def test_robust_ignores_nan():
    r = dc.robust([1.0, 2.0, 3.0, np.nan])
    assert r["n"] == 3 and r["median"] == 2.0 and np.isclose(r["mad_sigma"], 1.4826)
    assert dc.robust([np.nan])["n"] == 0


def _table(n=200, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.06, 1.0, n)
    t = pd.DataFrame({"ebv_a1": a, "ebv_a1_err": 0.02, "d_dr4": rng.uniform(400, 3000, n)})
    for tag in ("dr3", "dr4"):
        t[f"b19_{tag}_p50"] = a
        t[f"b19_{tag}_p16"], t[f"b19_{tag}_p84"] = a - 0.01, a + 0.01
    t["ebv_gsp"] = 1.2 * a
    t["sfd"] = a + 0.3
    return t


def test_summarize_recovers_offsets_and_scales():
    s = dc.summarize(_table())
    assert s["n"] == 200
    assert abs(s["b19_dr4_native"]["median"]) < 1e-12 and np.isclose(s["b19_dr4_native"]["scale"], 1.0)
    assert np.isclose(s["b19_dr4_x0.884"]["scale"], dc.B19_TO_EBV)
    assert np.isclose(s["gsp"]["scale"], 1.2)
    assert np.isclose(s["sfd"]["median"], 0.3)
    assert s["frac_changed_gt_0.02"] == 0.0
    assert "e23" not in s


def test_plot_writes_file_with_optional_edenhofer_panel(tmp_path):
    t = _table(50)
    dc.plot(t, tmp_path / "a.png")
    t["ebv_e23"] = np.where(t.d_dr4 < dc.E23_MAX_PC, t.ebv_a1, np.nan)
    s = dc.plot(t, tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 0 and (tmp_path / "b.png").stat().st_size > 0
    assert s["e23"]["n"] == int((t.d_dr4 < dc.E23_MAX_PC).sum())


def test_infer_pl_recovers_mu_and_ebv_and_masks_short_levers():
    import model

    bands = ["g", "r", "i", "J", "H", "Ks"]
    R = model.ext_coeff(bands)
    coef = pd.DataFrame({"band": bands, "M0": np.linspace(1.9, 1.0, 6), "alpha": -3.0, "sigma_int": 0.15})
    rng = np.random.default_rng(1)
    n = 40
    per, mu, ebv = rng.uniform(1.0, 4.0, n), rng.uniform(8, 12, n), rng.uniform(0, 0.8, n)
    a1 = pd.DataFrame({"Name": [f"TMTS J{i}" for i in range(n)], "Per": per})
    for j, b in enumerate(bands):
        a1[f"{b}mag"] = mu + coef.M0[j] - 3.0 * np.log10(per / model.P0_HOURS) + R[j] * ebv
        a1[f"e_{b}mag"] = 0.01
    a1.loc[0, ["gmag", "rmag", "imag"]] = np.nan          # only J, H, Ks left: 3 bands, no colour lever
    a1.loc[1, ["Jmag", "Hmag"]] = np.nan                  # 4 bands spanning optical to Ks: kept
    out = dc.infer_pl(a1, coef)
    assert out.name[0] == "TMTSJ0" and np.isnan(out.ebv_pl[0]) and np.isnan(out.mu_pl[0])
    assert np.allclose(out.mu_pl[1:], mu[1:]) and np.allclose(out.ebv_pl[1:], ebv[1:])
    assert out.n_pl[1] == 4 and (out.ebv_pl_err[1:] > 0).all() and out.ebv_pl_err[1] > out.ebv_pl_err[2]


def test_summarize_pl_and_geometry_blocks():
    t = _table()
    t["b"] = 0.0
    t["ebv_pl"], t["ebv_pl_err"], t["n_pl"] = t.ebv_a1 + 0.05, 0.06, 8
    t["mu_dr4"] = 5 * np.log10(t.d_dr4) - 5
    t["mu_pl"], t["mu_pl_err"] = t.mu_dr4 + 0.1, 0.1
    s = dc.summarize(t)
    assert np.isclose(s["pl"]["minus_a1"]["median"], 0.05) and np.isclose(s["pl"]["mu_minus_dr4"]["median"], 0.1)
    assert np.isclose(s["pl"]["corr_a1"], 1.0) and s["pl"]["dist_frac_pct"] < 1e-6
    assert s["geometry"]["abs_z_pc_median"] == 0.0 and s["geometry"]["pct_abs_b_lt_10"] == 100.0


def test_plot_vs_distance_bins(tmp_path):
    t = _table(120)
    t["ebv_pl"] = t.ebv_a1 + 0.05
    out = dc.plot_vs_distance(t, tmp_path / "d.png", nbin=4)
    assert (tmp_path / "d.png").stat().st_size > 0
    assert len(out["P-L photometric"]["median"]) == 4 and np.allclose(out["P-L photometric"]["median"], 0.05)
    assert np.allclose(out["SFD98 (2D)"]["median"], 0.3)


def test_distance_trend_detects_slope_and_flatness():
    rng = np.random.default_rng(3)
    d = rng.uniform(400, 4000, 400)
    up = dc.distance_trend(d, 1e-4 * d + rng.normal(0, 0.01, 400))
    flat = dc.distance_trend(d, rng.normal(0, 0.01, 400))
    assert up["spearman"] > 0.9 and up["far"]["median"] > up["near"]["median"] + 0.2
    assert abs(flat["spearman"]) < 0.15 and len(flat["bins"]) == dc.NBIN
    assert up["near"]["d_kpc"] < up["far"]["d_kpc"] and sum(b["n"] for b in up["bins"]) == 400
    assert dc.distance_trend(d[:5], d[:5]) == {"n": 5}
