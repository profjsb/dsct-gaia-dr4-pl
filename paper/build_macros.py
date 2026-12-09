"""Build the paper's numbers: macros.tex, provenance.csv and the generated tables.

    uv run python p2_dsct_pl_relations/paper/build_macros.py            # write
    uv run python p2_dsct_pl_relations/paper/build_macros.py --check    # fail if the files on disk differ

Every number in ms.tex is written as \\val{key}. Each key is defined here from exactly one of
  csv         a cell of a committed results/*.csv (file, row selector, column)
  json        a field of a committed results/*.json
  code        a constant in a script (imported, or asserted present in the source text by a regex)
  derived     arithmetic on other keys (the keys and the formula are recorded)
  literature  a value from another paper (paper/literature_values.csv: source, locator, URL)
provenance.csv lists, for each key: printed value, unrounded value, kind, source file, selector, the
script that wrote the source file, the file's SHA-256 and the last commit that touched it.
No fit is rerun here; nothing is read from the network.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
REPO = P2 if (P2 / ".git").exists() else P2.parent
SCRIPTS = P2 / "scripts"
RESULTS = P2 / "results"
sys.path.insert(0, str(SCRIPTS))

import model  # noqa: E402
import p2exp  # noqa: E402

BANDS = ["g", "r", "i", "z", "y", "J", "H", "Ks", "W1", "W2", "W3"]
IR = ["J", "H", "Ks", "W1", "W2"]
OPT_RED = ["r", "i", "z", "y"]
STREAM_D_KPC = 50
WRITER = {  # which script wrote each source file
    "results/m0_parallax_fits.csv": "scripts/fit_parallax.py",
    "results/m0_parallax_fits.json": "scripts/fit_parallax.py",
    "results/exp1b_inflation.csv": "scripts/exp1b_inflation.py",
    "results/exp1c_cut_refit.csv": "scripts/exp1c_cut_refit.py",
    "results/exp2_gaia_bands.csv": "scripts/exp2_gaia_bands.py",
    "results/exp3_feh_fits.csv": "scripts/exp3_metallicity.py",
    "results/exp3_feh_compare.csv": "scripts/exp3_metallicity.py",
    "results/exp1_pull_by_G.csv": "scripts/exp1_pulls.py",
    "results/exp1_pull_vs_property.csv": "scripts/exp1_pulls.py",
    "results/table2_repro_final.csv": "scripts/reproduce_table2.py",
    "results/table2_repro_final.json": "scripts/reproduce_table2.py",
    "results/paper_sample_stats.json": "paper/sample_stats.py",
    "results/dust_compare.json": "scripts/dust_compare.py",
    "results/exp4_review.json": "scripts/exp4_review.py",
    "results/exp5_mcmc.json": "scripts/exp5_mcmc.py",
    "results/exp5_review2.json": "scripts/exp5_review2.py",
    "paper/literature_values.csv": "(transcribed; see the row's source and URL)",
}


# ---------------------------------------------------------------- formatting
def num(x: float, nd: int, sign: bool = False) -> str:
    if nd < 0:                              # round to 10^-nd, print as an integer with a thousands separator
        n = int(round(x, nd))
        return ("+" if sign and n > 0 else "") + f"{n:,}".replace(",", "{,}")
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if float(s) == 0:                       # no "-0.000"
        s = ("+" if sign else "") + f"{0:.{nd}f}"
    return s


def integer(n) -> str:
    assert float(n) == int(n), n
    return f"{int(n):,}".replace(",", "{,}")


# ---------------------------------------------------------------- registry
class Registry:
    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def add(self, key, raw, tex, kind, source, selector, note="") -> None:
        assert re.fullmatch(r"[A-Za-z0-9.\-]+", key), f"bad key {key!r}"
        assert key not in self.rows, f"duplicate key {key}"
        if isinstance(raw, float) and not np.isfinite(raw):
            raise ValueError(f"{key}: non-finite value from {source} [{selector}]")
        self.rows[key] = {"key": key, "tex": tex, "raw": raw, "kind": kind, "source": source,
                          "selector": selector, "script": WRITER.get(source, source if kind == "code" else ""),
                          "note": note}

    def raw(self, key):
        return self.rows[key]["raw"]


R = Registry()


@lru_cache(None)
def _csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(P2 / rel)


@lru_cache(None)
def _json(rel: str):
    return json.loads((P2 / rel).read_text())


def from_csv(key, rel, where: dict, col, nd=3, scale=1.0, sign=False, as_int=False) -> None:
    df = _csv(rel)
    m = np.ones(len(df), bool)
    for k, v in where.items():
        m &= (df[k] == v).to_numpy()
    assert m.sum() == 1, f"{key}: {rel} {where} matched {m.sum()} rows"
    x = df.loc[m, col].iloc[0]
    sel = ", ".join(f"{k}={v}" for k, v in where.items()) + f"; column {col}" + (f"; x{scale:g}" if scale != 1 else "")
    if as_int:
        R.add(key, int(x), integer(x), "csv", rel, sel)
    else:
        x = float(x) * scale
        R.add(key, x, num(x, nd, sign), "csv", rel, sel)


def from_json(key, rel, path, nd=None, scale=1.0, sign=False) -> None:
    x = _json(rel)
    for p in path.split("/"):
        x = x[p]
    sel = path + (f"; x{scale:g}" if scale != 1 else "")
    if nd is None:
        R.add(key, int(x), integer(x), "json", rel, sel)
    else:
        x = float(x) * scale
        R.add(key, x, num(x, nd, sign), "json", rel, sel)


def from_code(key, value, rel, pattern, nd=None, sign=False, note="") -> None:
    """A constant in a script. ``pattern`` (regex) must match the source text, so a changed constant fails here."""
    text = (P2 / rel).read_text()
    assert re.search(pattern, text), f"{key}: /{pattern}/ not found in {rel}"
    tex = integer(value) if nd is None else num(float(value), nd, sign)
    R.add(key, value, tex, "code", rel, f"regex /{pattern}/", note)


def derived(key, fn, deps: list[str], formula: str, nd=3, sign=False, as_int=False) -> None:
    x = fn(*[R.raw(d) for d in deps])
    tex = integer(x) if as_int else num(float(x), nd, sign)
    R.add(key, int(x) if as_int else float(x), tex, "derived", "macros", f"{formula} with " + ", ".join(deps))


# ---------------------------------------------------------------- definitions
def define_sample() -> None:
    S = "results/paper_sample_stats.json"
    j = lambda key, path, nd=None, scale=1.0, sign=False: from_json(key, S, path, nd, scale, sign)  # noqa: E731
    # Table A.1 as deposited
    j("n.stars", "tablea1/n_stars"); j("n.dsct", "tablea1/n_dsct"); j("n.hads", "tablea1/n_hads")
    j("n.mags", "tablea1/n_mags"); j("n.feh.lamost", "tablea1/n_feh_lamost"); j("n.bands", "tablea1/n_bands")
    j("n.minbands", "tablea1/min_bands_per_star")
    j("per.min", "tablea1/period_h_min", 2); j("per.med", "tablea1/period_h_median", 2)
    j("per.max", "tablea1/period_h_max", 2)
    j("mod.raw", "tablea1/mod_minus_mu_raw_dr3_median", 3, sign=True)
    j("mod.z5", "tablea1/mod_minus_mu_z5_dr3_median", 3, sign=True)
    j("mod.z5.sd", "tablea1/mod_minus_mu_z5_dr3_robust_sd", 3)
    j("poe.min", "tablea1/plx_over_err_dr3_min_from_emod", 0)
    # DR3 match
    j("dr3.n", "dr3_match/n_matched"); j("dr3.sep.med", "dr3_match/sep_arcsec_median", 2)
    j("dr3.sep.max", "dr3_match/sep_arcsec_max", 2); j("dr3.nmulti", "dr3_match/n_multi_candidate")
    j("z5.med", "dr3_match/z5_median_mas", 0, 1e3); j("z5.min", "dr3_match/z5_min_mas", 0, 1e3)
    j("z5.max", "dr3_match/z5_max_mas", 0, 1e3)
    # DR3 -> DR4
    D = "dr4_match/"
    for key, f in (("dr4.n", "n_matched"), ("dr4.nprob", "n_probable_match"), ("dr4.nsame", "n_same_id"),
                   ("dr4.nchanged", "n_changed_id"), ("dr4.nmulti", "n_multi_candidate"), ("dr4.nnoplx", "n_no_parallax"),
                   ("dr4.nplx", "n_with_parallax"), ("dr4.nnobias", "n_parallax_no_bias"), ("dr4.nusable", "n_usable"),
                   ("n.fit", "n_both"), ("n.fit.hads", "n_both_hads"), ("n.fit.dsct", "n_both_dsct"),
                   ("n.fit.mags", "n_mags_both"), ("n.ruwe", "n_ruwe_ok"), ("n.cut", "n_quality_cut"),
                   ("n.clean", "n_clean"), ("n.ruwe4.bad", "n_ruwe4_gt14"),
                   ("dr4.nacc", "no_parallax_origin/nss_acceleration_astro"),
                   ("dr4.norbit", "no_parallax_origin/nss_two_body_orbit"),
                   ("dr4.np95", "astrometric_params/95"), ("dr4.np31", "astrometric_params/31")):
        j(key, D + f)
    j("dr4.pctsame", D + "frac_same_id_pct", 1); j("dr4.pctnoplx", D + "frac_no_parallax_pct", 1)
    j("dr4.dG.med", D + "dG_median", 3, sign=True); j("dr4.dG.max", D + "dG_max_abs", 3)
    for b in BANDS + ["G", "BP", "RP", "WG"]:
        j(f"n.fit.{b}", D + f"n_mags_both_by_band/{b}")
    for b in BANDS:
        j(f"n.all.{b}", f"tablea1/n_mags_by_band/{b}")
    # parallax errors and biases
    P = "parallax/"
    j("err.ratio", P + "err_ratio_median", 2); j("err.ratio.lo", P + "err_ratio_p16", 2)
    j("err.ratio.hi", P + "err_ratio_p84", 2); j("err.n", P + "n_err_ratio")
    for lab in ("lt12", "12to13", "13to14", "14to15", "gt15"):
        j(f"err.ratio.{lab}", P + f"err_ratio_by_G/{lab}/median", 2); j(f"err.n.{lab}", P + f"err_ratio_by_G/{lab}/n")
        j(f"bias.med.{lab}", P + f"bias4_median_by_G_uas/{lab}", 0)
    j("e3.med", P + "e3_median_uas", 1); j("e4.med", P + "e4_median_uas", 1)
    j("bias.n", P + "bias4_n"); j("bias.med", P + "bias4_median_uas", 0); j("bias.lo", P + "bias4_p16_uas", 0)
    j("bias.hi", P + "bias4_p84_uas", 0); j("bias.min", P + "bias4_min_uas", 0); j("bias.max", P + "bias4_max_uas", 0)
    j("z5.med.fit", P + "z5_median_both_uas", 0)
    j("diff.raw", P + "raw_diff_median_uas", 0, sign=True); j("diff.corr", P + "corr_diff_median_uas", 0, sign=True)
    j("plx.med", P + "plx4_corr_median_mas", 2); j("poe4.med", P + "plx4_over_err_median", 0)
    j("poe3.med", P + "plx3_over_err_median", 0)
    j("G.med", P + "G_median", 1); j("G.p05", P + "G_p05", 1); j("G.p95", P + "G_p95", 1)
    j("teff.med", P + "teff_median", -2)
    j("dmu.bias", P + "dmu_from_median_bias_mag", 2)
    # metallicity counts
    M = "metallicity/"
    j("n.fit.lamost", M + "n_lamost_in_fit"); j("n.fit.xp", M + "n_xp_in_fit")
    j("feh.lamost.sd", M + "lamost_feh_robust_sd", 2); j("feh.lamost.med", M + "lamost_feh_median", 2, sign=True)
    # control sample
    j("ctrl.nfetched", "control/n_rows_fetched"); j("ctrl.n", "control/n_colour_matched")
    j("ctrl.bprp.lo", "control/bp_rp_lo", 2); j("ctrl.bprp.hi", "control/bp_rp_hi", 2)
    # wavelengths and extinction coefficients
    for b in BANDS + ["G", "BP", "RP"]:
        j(f"lam.{b}", f"extinction/lambda_eff_um/{b}", 3 if b not in ("W3",) else 2)
        j(f"R.{b}", f"extinction/A_over_EBV/{b}", 3)
    j("ebv.med", "extinction/ebv_median", 2)


M0CASES = {"DR3 raw": "dr3raw", "DR3 Z5": "dr3z5", "DR3 Z5 + dplx": "dr3z5dplx", "DR4 raw": "dr4raw",
           "DR4 bias": "dr4bias", "DR4 bias + dplx": "dr4biasdplx", "DR3 Z5 [RUWE<1.4]": "dr3z5.ruwe",
           "DR4 bias [RUWE<1.4]": "dr4bias.ruwe", "DR3 Z5 + dplx [RUWE<1.4]": "dr3z5dplx.ruwe",
           "DR4 bias + dplx [RUWE<1.4]": "dr4biasdplx.ruwe"}
COLS = (("alpha", "alpha"), ("alphasd", "alpha_sd"), ("M0", "M0"), ("M0sd", "M0_sd"), ("s", "sigma_int"),
        ("ssd", "sigma_int_sd"))


def define_fits() -> None:
    F = "results/m0_parallax_fits.csv"
    for case, tag in M0CASES.items():
        for b in BANDS:
            for k, c in COLS:
                from_csv(f"pl.{tag}.{b}.{k}", F, {"case": case, "band": b}, c)
        if "dplx" in case:
            from_csv(f"pl.{tag}.dplx", F, {"case": case, "band": "Ks"}, "dplx_uas", 1, sign=True)
            from_csv(f"pl.{tag}.dplxsd", F, {"case": case, "band": "Ks"}, "dplx_sd_uas", 1)
        from_json(f"pl.{tag}.rhat", "results/m0_parallax_fits.json", f"{case}/rhat", 3)
    # floor / quality-cut refits
    F = "results/exp1c_cut_refit.csv"
    for rel in ("DR4", "DR3"):
        for samp in ("all", "cut"):
            for f in (0, 15):
                case, tag = f"{rel} {samp} f={f}", f"fl.{rel.lower()}.{samp}.f{f}"
                for b in BANDS:
                    for k, c in COLS:
                        from_csv(f"{tag}.{b}.{k}", F, {"case": case, "band": b}, c)
                from_csv(f"{tag}.rhat", F, {"case": case, "band": "Ks"}, "rhat", 3)
                from_csv(f"{tag}.N", F, {"case": case, "band": "Ks"}, "N", as_int=True)
    # error-inflation scan, Ks only
    F = "results/exp1b_inflation.csv"
    for case in _csv(F).case.unique():
        rel, k, f = re.fullmatch(r"(DR[34]) k=([\d.]+) f=(\d+)", case).groups()
        tag = f"infl.{rel.lower()}.k{k.replace('.', 'p')}.f{f}"
        for kk, c in COLS:
            from_csv(f"{tag}.Ks.{kk}", F, {"case": case, "band": "Ks"}, c)
        from_csv(f"{tag}.rhat", F, {"case": case, "band": "Ks"}, "rhat", 2)
    # Gaia bands
    F = "results/exp2_gaia_bands.csv"
    for case, tag, bands in (("11 bands", "gb.11", BANDS), ("11 + G BP RP", "gb.14", BANDS + ["G", "BP", "RP"]),
                             ("11 + WG", "gb.wg", BANDS + ["WG"])):
        for b in bands:
            for k, c in COLS:
                from_csv(f"{tag}.{b}.{k}", F, {"case": case, "band": b}, c)
        from_csv(f"{tag}.rhat", F, {"case": case, "band": "Ks"}, "rhat", 3)
    for k, c in COLS[:4]:
        from_csv(f"gb.14.WGd.{k}", F, {"case": "11 + G BP RP", "band": "WG (derived)"}, c)
    # metallicity fits
    F = "results/exp3_feh_fits.csv"
    for case, tag in (("same-star no feh", "feh.same.none"), ("same-star LAMOST", "feh.same.lamost"),
                      ("same-star XP mh_gspphot", "feh.same.xp"), ("all no feh", "feh.all.none"),
                      ("all XP mh_gspphot", "feh.all.xp")):
        for b in BANDS:
            for k, c in COLS:
                from_csv(f"{tag}.{b}.{k}", F, {"case": case, "band": b}, c)
            if "no feh" not in case:
                from_csv(f"{tag}.{b}.beta", F, {"case": case, "band": b}, "beta", 3, sign=True)
                from_csv(f"{tag}.{b}.betasd", F, {"case": case, "band": b}, "beta_sd")
        from_csv(f"{tag}.N", F, {"case": case, "band": "Ks"}, "N", as_int=True)
        from_csv(f"{tag}.rhat", F, {"case": case, "band": "Ks"}, "rhat", 3)
    F = "results/exp3_feh_compare.csv"
    for col, tag in (("mh_gspphot", "xp"), ("mh_gspspec_calib", "rvs")):
        from_csv(f"fehcmp.{tag}.N", F, {"column": col}, "N", as_int=True)
        from_csv(f"fehcmp.{tag}.med", F, {"column": col}, "median_diff", 2, sign=True)
        from_csv(f"fehcmp.{tag}.sd", F, {"column": col}, "robust_sd", 2)
        from_csv(f"fehcmp.{tag}.rho", F, {"column": col}, "spearman_clipped", 2)
        from_csv(f"fehcmp.{tag}.slope", F, {"column": col}, "slope_clipped", 2)
        from_csv(f"fehcmp.{tag}.rms", F, {"column": col}, "rms", 2)
    # reproduction of Guo+2025 Table 2 (mode="mu"), and the Table 2 values as held in scripts/model.py TABLE2
    F = "results/table2_repro_final.csv"
    for b in BANDS:
        for k, c in COLS:
            from_csv(f"repro.{b}.{k}", F, {"band": b}, c)
        from_csv(f"repro.{b}.dalpha", F, {"band": b}, "d_alpha", 3, sign=True)
        from_csv(f"repro.{b}.dM0", F, {"band": b}, "d_M0", 3, sign=True)
        from_csv(f"repro.{b}.ds", F, {"band": b}, "d_s", 3, sign=True)
        for k, i, nd in (("alpha", 0, 3), ("M0", 1, 3), ("s", 2, 3)):
            v = model.TABLE2[b][i]
            assert abs(v - float(_csv(F).set_index("band").loc[b, {"alpha": "alpha_paper", "M0": "M0_paper",
                                                                    "s": "sigma_int_paper"}[k]])) < 1e-9
            R.add(f"guo.{b}.{k}", v, num(v, nd), "literature", "scripts/model.py",
                  f"TABLE2['{b}'][{i}]", "Guo et al. 2025, A&A 699, A115, Table 2")
    from_json("repro.rhat", "results/table2_repro_final.json", "rhat", 3)
    # parallax-difference pulls
    F = "results/exp1_pull_by_G.csv"
    bins = {"(0, 12]": "lt12", "(12, 13]": "12to13", "(13, 14]": "13to14", "(14, 15]": "14to15", "(15, 22]": "gt15",
            "(0, 22]": "all"}
    for samp, st in (("dSct all", "ds.all"), ("dSct clean", "ds.clean"), ("control all", "ct.all"),
                     ("control clean", "ct.clean")):
        for b, bt in bins.items():
            w = {"sample": samp, "bin": b}
            from_csv(f"pull.{st}.{bt}.N", F, w, "N", as_int=True)
            from_csv(f"pull.{st}.{bt}.hyp", F, w, "pull_indep", 2)
            from_csv(f"pull.{st}.{bt}.nest", F, w, "pull_nested", 2)
            from_csv(f"pull.{st}.{bt}.rho1", F, w, "pull_rho_m1", 2)
            from_csv(f"pull.{st}.{bt}.se", F, w, "pull_se_rel", 2)
            from_csv(f"pull.{st}.{bt}.exc", F, w, "excess", 0)
            from_csv(f"pull.{st}.{bt}.ratio", F, w, "e4_over_e3", 2)
    # delta Sct fit-sample stars that Gaia's phot_variable_flag calls NON_VARIABLE (the control's selection flag)
    from_csv("pull.ds.flag.nonvar.N", "results/exp1_pull_vs_property.csv",
             {"variable": "phot_variable_flag", "bin": "NON_VARIABLE"}, "N", as_int=True)


def define_code() -> None:
    sig = inspect.signature(model.build_model).parameters
    c = from_code
    assert model.P0_HOURS == 2.23 and sig["rv"].default == 3.1 and sig["scatter_sd"].default == 0.5
    assert sig["mu_bounds"].default == (4.0, 18.0) and model.WG_COEFF == 1.90
    assert inspect.signature(p2exp.gaia_band_obs).parameters["mag_err"].default == 0.01
    c("c.P0", 2.23, "scripts/model.py", r"P0_HOURS = 2\.23", 2)
    c("c.RV", 3.1, "scripts/model.py", r"rv: float = 3\.1", 1)
    c("c.prior.alpha", 5, "scripts/model.py", r'pm\.Normal\("alpha", 0\.0, 5\.0')
    c("c.prior.M0", 3, "scripts/model.py", r'pm\.Normal\("M0", 0\.0, 3\.0')
    c("c.prior.s", 0.5, "scripts/model.py", r"scatter_sd: float = 0\.5", 1)
    c("c.prior.beta", 1, "scripts/model.py", r'pm\.Normal\("beta_feh", 0\.0, 1\.0')
    c("c.prior.dplx", 30, "scripts/model.py", r'pm\.Normal\("dplx", 0\.0, 0\.03\)', note="0.03 mas")
    c("c.mu.lo", 4, "scripts/model.py", r"mu_bounds=\(4\.0, 18\.0\)")
    c("c.mu.hi", 18, "scripts/model.py", r"mu_bounds=\(4\.0, 18\.0\)")
    c("c.wg", 1.90, "scripts/model.py", r"WG_COEFF = 1\.90", 2)
    c("c.cone", 3, "scripts/match_dr3.py", r"RADIUS_ARCSEC = 3\.0")
    c("c.sep", 1.5, "scripts/exp_common.py", r"s\.sep_arcsec < 1\.5", 1)
    c("c.ruwe", 1.4, "scripts/fit_parallax.py", r"s\.ruwe4 < 1\.4\)\.to_numpy\(\) & \(s\.ruwe3 < 1\.4\)", 1)
    c("c.cut.ruwe", 1.1, "scripts/exp1c_cut_refit.py", r"s\.ruwe4 < 1\.1\) & \(s\.ruwe3 < 1\.1\)", 1)
    c("c.cut.aen", 0.05, "scripts/exp1c_cut_refit.py", r"astrometric_excess_noise < 0\.05", 2)
    c("c.cut.p5", 31, "scripts/exp1c_cut_refit.py", r"astrometric_params\.isin\(\[31, 95\]\)")
    c("c.cut.p6", 95, "scripts/exp1c_cut_refit.py", r"astrometric_params\.isin\(\[31, 95\]\)")
    c("c.chains", 4, "scripts/fit_parallax.py", r"chains=4")
    c("c.draws", 1000, "scripts/fit_parallax.py", r"\(8000, 6000\) if off else \(1000, 1500\)")
    c("c.tune", 1500, "scripts/fit_parallax.py", r"\(8000, 6000\) if off else \(1000, 1500\)")
    c("c.draws.dplx", 8000, "scripts/fit_parallax.py", r"\(8000, 6000\) if off else \(1000, 1500\)")
    c("c.tune.dplx", 6000, "scripts/fit_parallax.py", r"\(8000, 6000\) if off else \(1000, 1500\)")
    c("c.draws.cut", 800, "scripts/exp1c_cut_refit.py", r"draws=800, tune=1200, chains=4")
    c("c.tune.cut", 1200, "scripts/exp1c_cut_refit.py", r"draws=800, tune=1200, chains=4")
    c("c.feh.lo", -1.5, "scripts/exp3_metallicity.py", r"FEH_LO, FEH_HI = -1\.5, 0\.8", 1)
    c("c.feh.hi", 0.8, "scripts/exp3_metallicity.py", r"FEH_LO, FEH_HI = -1\.5, 0\.8", 1, sign=True)
    c("c.feh.pivot", -0.1, "scripts/exp3_metallicity.py", r"PIVOT = -0\.1", 1)
    c("c.gaia.magerr", 0.01, "scripts/p2exp.py", r"mag_err: float = 0\.01", 2)
    c("c.ctrl.gmin", 11.5, "queries/05_control_dr4_vs_dr3.adql", r"BETWEEN 11\.5 AND 16", 1)
    c("c.ctrl.gmax", 16, "queries/05_control_dr4_vs_dr3.adql", r"BETWEEN 11\.5 AND 16")
    c("c.ctrl.dec", -10, "queries/05_control_dr4_vs_dr3.adql", r"g\.dec > -10")
    for i, g in enumerate((12, 13, 14, 15), 1):
        c(f"c.gbin.{i}", g, "scripts/exp1_pulls.py", r"gb = \[0, 12, 13, 14, 15, 22\]")
    c("c.clip.lo", 2, "scripts/exp1_pulls.py", r"quantile\(0\.02\), s\.bp_rp\.quantile\(0\.98\)", note="percentile")
    c("c.clip.hi", 98, "scripts/exp1_pulls.py", r"quantile\(0\.02\), s\.bp_rp\.quantile\(0\.98\)", note="percentile")
    c("c.pct.lo", 5, "paper/sample_stats.py", r'"G_p05": q\(b\.g_mag, 5\), "G_p95": q\(b\.g_mag, 95\)', note="percentile")
    c("c.pct.hi", 95, "paper/sample_stats.py", r'"G_p05": q\(b\.g_mag, 5\), "G_p95": q\(b\.g_mag, 95\)', note="percentile")
    c("c.sig.lo", 16, "paper/sample_stats.py", r'"err_ratio_p16": q\(r, 16\), "err_ratio_p84": q\(r, 84\)', note="percentile")
    c("c.sig.hi", 84, "paper/sample_stats.py", r'"err_ratio_p16": q\(r, 16\), "err_ratio_p84": q\(r, 84\)', note="percentile")
    c("c.hours.per.day", 24, "paper/build_macros.py", r"hours per day", note="unit conversion")
    c("c.stream.d", STREAM_D_KPC, "paper/build_macros.py", r"STREAM_D_KPC = 50",
      note="fiducial halo tidal-stream distance (kpc)")
    from_csv("infl.f30.f", "results/exp1b_inflation.csv", {"case": "DR4 k=1.0 f=30", "band": "Ks"}, "f_uas", as_int=True)
    # the floor value is the f_uas column of the refit table
    f = sorted(set(_csv("results/exp1c_cut_refit.csv").f_uas) - {0})
    assert f == [15]
    R.add("c.floor", 15, "15", "csv", "results/exp1c_cut_refit.csv", "unique non-zero f_uas")


def define_derived() -> None:
    d = derived
    sub = lambda a, b: a - b  # noqa: E731
    for b in BANDS:
        d(f"d.M0.{b}", sub, [f"pl.dr4bias.{b}.M0", f"pl.dr3z5.{b}.M0"], "a - b", 3, sign=True)
        d(f"d.alpha.{b}", sub, [f"pl.dr4bias.{b}.alpha", f"pl.dr3z5.{b}.alpha"], "a - b", 3, sign=True)
        d(f"d.fl.M0.{b}", sub, [f"fl.dr4.all.f15.{b}.M0", f"fl.dr4.all.f0.{b}.M0"], "a - b", 3, sign=True)
        d(f"d.fl.alpha.{b}", sub, [f"fl.dr4.all.f15.{b}.alpha", f"fl.dr4.all.f0.{b}.alpha"], "a - b", 3, sign=True)
        d(f"d.gb.s.{b}", sub, [f"gb.11.{b}.s", f"gb.14.{b}.s"], "a - b", 3)
        d(f"d.repro.nsig.{b}", lambda a, s: abs(a) / s, [f"repro.{b}.dalpha", f"repro.{b}.alphasd"], "|a| / b", 1)
    allb = lambda pre: [f"{pre}.{b}" for b in BANDS]  # noqa: E731
    d("d.M0.absmax", lambda *x: max(abs(v) for v in x), allb("d.M0"), "max |x|", 3)
    d("d.M0.absmin", lambda *x: min(abs(v) for v in x), allb("d.M0"), "min |x|", 3)
    d("d.alpha.min", lambda *x: min(x), allb("d.alpha"), "min x", 2, sign=True)
    d("d.alpha.max", lambda *x: max(x), allb("d.alpha"), "max x", 2, sign=True)
    d("d.alpha.Ks.nsig", lambda a, s3, s4: abs(a) / np.hypot(s3, s4),
      ["d.alpha.Ks", "pl.dr3z5.Ks.alphasd", "pl.dr4bias.Ks.alphasd"], "|a| / hypot(b, c)", 1)
    d("d.fl.M0.absmax", lambda *x: max(abs(v) for v in x), allb("d.fl.M0"), "max |x|", 3)
    d("d.gb.s.min", lambda *x: min(x), [f"d.gb.s.{b}" for b in BANDS if b != "W3"], "min x (W3 excluded)", 3)
    d("d.gb.s.max", lambda *x: max(x), [f"d.gb.s.{b}" for b in BANDS if b != "W3"], "max x (W3 excluded)", 3)
    d("d.repro.nsig.max", lambda *x: max(x), allb("d.repro.nsig"), "max x", 1)
    d("d.repro.dM0.min", lambda *x: min(x), [f"repro.{b}.dM0" for b in BANDS], "min x", 3, sign=True)
    d("d.repro.dM0.max", lambda *x: max(x), [f"repro.{b}.dM0" for b in BANDS], "max x", 3, sign=True)
    d("d.repro.ds.absmax", lambda *x: max(abs(v) for v in x), [f"repro.{b}.ds" for b in BANDS], "max |x|", 3)
    # raw vs corrected zero points
    d("d.raw.dr3", sub, ["pl.dr3z5.Ks.M0", "pl.dr3raw.Ks.M0"], "a - b", 2)
    d("d.raw.dr4", sub, ["pl.dr4bias.Ks.M0", "pl.dr4raw.Ks.M0"], "a - b", 2)
    d("d.dplx.M0.dr3", sub, ["pl.dr3z5dplx.Ks.M0", "pl.dr3z5.Ks.M0"], "a - b", 3, sign=True)
    d("d.dplx.M0.dr4", sub, ["pl.dr4biasdplx.Ks.M0", "pl.dr4bias.Ks.M0"], "a - b", 3, sign=True)
    d("d.dplx.nsig.dr3", lambda a, s: a / s, ["pl.dr3z5dplx.dplx", "pl.dr3z5dplx.dplxsd"], "a / b", 0)
    d("d.dplx.nsig.dr4", lambda a, s: a / s, ["pl.dr4biasdplx.dplx", "pl.dr4biasdplx.dplxsd"], "a / b", 1)
    d("d.bias.z5", sub, ["bias.med", "z5.med.fit"], "a - b", 0, sign=True)
    d("d.errgain", lambda r: 1 / r**2, ["err.ratio"], "1 / a^2", 1)
    # floor sensitivity
    d("d.fl.M0.dr43", sub, ["fl.dr4.all.f15.Ks.M0", "fl.dr3.all.f15.Ks.M0"], "a - b", 3, sign=True)
    d("d.cut.alpha.Ks", sub, ["fl.dr4.cut.f0.Ks.alpha", "fl.dr4.all.f0.Ks.alpha"], "a - b", 2, sign=True)
    d("d.cut.M0.Ks", sub, ["fl.dr4.cut.f15.Ks.M0", "fl.dr4.all.f0.Ks.M0"], "a - b", 3, sign=True)
    d("d.cut.ndrop", sub, ["n.fit", "n.cut"], "a - b", as_int=True)
    d("d.s.Ks.ratio", lambda a, b: a / b, ["pl.dr4bias.Ks.s", "pl.dr3z5.Ks.s"], "a / b", 1)
    # Gaia bands
    d("d.wg.alpha", sub, ["gb.wg.WG.alpha", "gb.wg.Ks.alpha"], "a - b", 2, sign=True)
    d("d.wg.sdratio", lambda a, b: a / b, ["gb.14.WGd.alphasd", "gb.wg.WG.alphasd"], "a / b", 1)
    # metallicity
    mean = lambda *x: float(np.mean(x))  # noqa: E731
    d("d.beta.lamost.ir", mean, [f"feh.same.lamost.{b}.beta" for b in IR], "mean x", 2, sign=True)
    d("d.beta.xp.ir", mean, [f"feh.same.xp.{b}.beta" for b in IR], "mean x", 2, sign=True)
    d("d.beta.xpall.ir", mean, [f"feh.all.xp.{b}.beta" for b in IR], "mean x", 2, sign=True)
    d("d.beta.ratio", lambda a, b: a / b, ["d.beta.xp.ir", "d.beta.lamost.ir"], "a / b", 1)
    d("d.beta.lamost.Ks.nsig", lambda a, s: abs(a) / s, ["feh.same.lamost.Ks.beta", "feh.same.lamost.Ks.betasd"],
      "|a| / b", 1)
    d("d.beta.xpall.Ks.nsig", lambda a, s: abs(a) / s, ["feh.all.xp.Ks.beta", "feh.all.xp.Ks.betasd"], "|a| / b", 1)
    d("d.beta.s.lamost", sub, ["feh.same.none.Ks.s", "feh.same.lamost.Ks.s"], "a - b", 3)
    d("d.beta.s.xpall", sub, ["feh.all.none.Ks.s", "feh.all.xp.Ks.s"], "a - b", 3)
    d("d.beta.atten", lambda sx, st: st**2 / (st**2 + sx**2), ["fehcmp.xp.sd", "feh.lamost.sd"],
      "b^2 / (a^2 + b^2)", 1)
    # text helpers
    d("n.bands.total", lambda n: n + 4, ["n.bands"], "a + 4 (G, BP, RP, WG)", as_int=True)
    d("d.central.pct", sub, ["c.pct.hi", "c.pct.lo"], "a - b", as_int=True)
    d("d.onesig.pct", sub, ["c.sig.hi", "c.sig.lo"], "a - b", as_int=True)
    d("d.clip.pct", sub, ["c.clip.hi", "c.clip.lo"], "a - b", as_int=True)
    d("d.baseline.ratio", lambda a, b: np.sqrt(a / b), ["lit.dr3.months", "lit.dr4.months"], "sqrt(a / b)", 2)
    d("d.raw.nsig.dr3", lambda a, b, s: (a - b) / s, ["pl.dr3z5.Ks.M0", "pl.dr3raw.Ks.M0", "pl.dr3z5.Ks.M0sd"],
      "(a - b) / c", 0)
    d("d.raw.nsig.dr4", lambda a, b, s: (a - b) / s, ["pl.dr4bias.Ks.M0", "pl.dr4raw.Ks.M0", "pl.dr4bias.Ks.M0sd"],
      "(a - b) / c", 0)
    d("d.M0.round", lambda *x: np.ceil(max(abs(v) for v in x) * 100) / 100,
      [f"d.M0.{b}" for b in IR] + [f"d.fl.M0.{b}" for b in IR], "ceil(100 max |x|) / 100 over J-W2", 2)
    d("d.dplx.up2", lambda a, s: a + 2 * s, ["pl.dr4biasdplx.dplx", "pl.dr4biasdplx.dplxsd"], "a + 2 b", 0)
    d("d.wg.alpha.abs", lambda a: abs(a), ["d.wg.alpha"], "|a|", 2)
    for b in BANDS:
        d(f"d.gb.M0.{b}", sub, [f"gb.14.{b}.M0", f"gb.11.{b}.M0"], "a - b", 3, sign=True)
    d("d.gb.M0.absmax", lambda *x: max(abs(v) for v in x), allb("d.gb.M0"), "max |x|", 3)
    d("d.fl.M0.optmin", lambda *x: min(x), [f"d.fl.M0.{b}" for b in "griz"], "min x", 3, sign=True)
    d("d.fl.M0.optmax", lambda *x: max(x), [f"d.fl.M0.{b}" for b in "griz"], "max x", 3, sign=True)
    d("d.nest.expect", lambda r: np.sqrt((1 - r**2) / (1 + r**2)), ["pull.ds.all.all.ratio"],
      "sqrt((1 - a^2) / (1 + a^2))", 2)
    d("d.feh.nratio", lambda a, b: a / b, ["n.fit.xp", "n.fit.lamost"], "a / b", 1)
    d("d.feh.alpha.Ks", sub, ["feh.all.xp.Ks.alpha", "feh.all.none.Ks.alpha"], "a - b", 2)
    d("d.bias.z5.abs", lambda a: abs(a), ["d.bias.z5"], "|a|", 0)
    d("d.beta.lamost.Ks.abs", lambda a: abs(a), ["feh.same.lamost.Ks.beta"], "|a|", 3)
    d("d.n.lost", sub, ["n.stars", "n.fit"], "a - b", as_int=True)
    d("d.dr4.nsepdrop", sub, ["dr4.nusable", "n.fit"], "a - b", as_int=True)
    # published relations moved to this paper's pivot: M(P0) = zp + slope (log10(P0 / 24 hours per day) - pivot)
    def at_p0(zp, a, piv, p0, hpd):
        return zp + a * (np.log10(p0 / hpd) - piv)
    d("d.logP0.days", lambda p0, hpd: np.log10(p0 / hpd), ["c.P0", "c.hours.per.day"], "log10(a / b)", 3)
    for ref, bands, piv in (("liu", ("G", "Ks", "WG"), None), ("jia", ("G", "Ks", "WG"), "band"),
                            ("jay", ("G", "Ks"), None), ("hey", ("G",), None), ("gdr4", ("G",), None)):
        for b in bands:
            pk = f"lit.{ref}.{b}.pivot" if piv == "band" else f"lit.{ref}.pivot"
            d(f"d.lit.{ref}.{b}.M", at_p0, [f"lit.{ref}.{b}.zp", f"lit.{ref}.{b}.alpha", pk, "c.P0", "c.hours.per.day"],
              "a + b (log10(d / e) - c)", 2)
    for ref in ("liu", "jay"):
        d(f"d.lit.{ref}.Ks.dM", sub, ["pl.dr4bias.Ks.M0", f"d.lit.{ref}.Ks.M"], "a - b", 2, sign=True)
    d("d.lit.guo.Ks.dM", sub, ["pl.dr4bias.Ks.M0", "guo.Ks.M0"], "a - b", 2, sign=True)
    gk = ["d.lit.liu.G.M", "d.lit.jia.G.M", "d.lit.jay.G.M", "d.lit.hey.G.M", "gb.14.G.M0"]
    d("d.lit.G.M.min", lambda *x: min(x), gk, "min x", 2)
    d("d.lit.G.M.max", lambda *x: max(x), gk, "max x", 2)
    ga = ["lit.liu.G.alpha", "lit.jia.G.alpha", "lit.jay.G.alpha", "lit.hey.G.alpha", "gb.14.G.alpha"]
    d("d.lit.G.alpha.min", lambda *x: min(x), ga, "min x", 2)
    d("d.lit.G.alpha.max", lambda *x: max(x), ga, "max x", 2)
    # largest R-hat among the fits behind Tables 2-4
    keys = [k for k in R.rows if k.endswith(".rhat") and not k.startswith("infl.")]
    d("d.rhat.max", lambda *x: max(x), keys, "max x", 3)
    d("d.rhat.infl.max", lambda *x: max(x), [k for k in R.rows if k.startswith("infl.") and k.endswith(".rhat")],
      "max x", 2)
    # fiducial halo tidal-stream distance benchmark (50 kpc, LSST-like red-optical bands r-y)
    d("d.stream.mu", lambda dist: 5 * np.log10(dist * 1e3 / 10), ["c.stream.d"], "5 log10(100 a)", 1)
    d("d.stream.r", lambda m0, mu: m0 + mu, ["pl.dr4bias.r.M0", "d.stream.mu"], "a + b", 1)
    d("d.stream.rmargin", sub, ["lit.lsst.depth.r", "d.stream.r"], "a - b", 1)
    df_pct = lambda *s: 100 * np.log(10) / 5 * np.array(s)  # noqa: E731
    d("d.stream.df.fl.min", lambda *s: float(np.min(df_pct(*s))),
      [f"fl.dr4.all.f15.{b}.s" for b in OPT_RED], "min 100 (ln 10 / 5) s over r-y", 1)
    d("d.stream.df.fl.max", lambda *s: float(np.max(df_pct(*s))),
      [f"fl.dr4.all.f15.{b}.s" for b in OPT_RED], "max 100 (ln 10 / 5) s over r-y", 1)
    d("d.stream.dkpc.fl.min", lambda dist, pct: dist * pct / 100,
      ["c.stream.d", "d.stream.df.fl.min"], "a b / 100", 1)
    d("d.stream.dkpc.fl.max", lambda dist, pct: dist * pct / 100,
      ["c.stream.d", "d.stream.df.fl.max"], "a b / 100", 1)
    d("d.stream.df.f0.min", lambda *s: float(np.min(df_pct(*s))),
      [f"pl.dr4bias.{b}.s" for b in OPT_RED], "min 100 (ln 10 / 5) s over r-y", 1)
    d("d.stream.df.f0.max", lambda *s: float(np.max(df_pct(*s))),
      [f"pl.dr4bias.{b}.s" for b in OPT_RED], "max 100 (ln 10 / 5) s over r-y", 1)
    d("d.stream.dkpc.f0.min", lambda dist, pct: dist * pct / 100,
      ["c.stream.d", "d.stream.df.f0.min"], "a b / 100", 1)
    d("d.stream.dkpc.f0.max", lambda dist, pct: dist * pct / 100,
      ["c.stream.d", "d.stream.df.f0.max"], "a b / 100", 1)
    d("d.stream.zpstat.min", lambda *s: float(np.min(df_pct(*s))),
      [f"pl.dr4bias.{b}.M0sd" for b in OPT_RED], "min 100 (ln 10 / 5) M0_sd over r-y", 1)
    d("d.stream.zpstat.max", lambda *s: float(np.max(df_pct(*s))),
      [f"pl.dr4bias.{b}.M0sd" for b in OPT_RED], "max 100 (ln 10 / 5) M0_sd over r-y", 1)
    d("d.stream.zpsys.min", lambda *x: float(np.min(df_pct(*[abs(v) for v in x]))),
      [f"d.fl.M0.{b}" for b in OPT_RED], "min 100 (ln 10 / 5) |dM0| over r-y", 1)
    d("d.stream.zpsys.max", lambda *x: float(np.max(df_pct(*[abs(v) for v in x]))),
      [f"d.fl.M0.{b}" for b in OPT_RED], "max 100 (ln 10 / 5) |dM0| over r-y", 1)
    d("d.beta.lamost.opt", mean, [f"feh.same.lamost.{b}.beta" for b in OPT_RED], "mean x over r-y", 2, sign=True)
    d("d.stream.feh.pct", lambda b: 100 * np.log(10) / 5 * abs(b),
      ["d.beta.lamost.opt"], "100 (ln 10 / 5) |a|", 0)


def define_dust() -> None:
    """Extinction comparison (scripts/dust_compare.py -> results/dust_compare.json) and its constants."""
    S, C = "results/dust_compare.json", "scripts/dust_compare.py"
    j = lambda key, path, nd=None, scale=1.0, sign=False: from_json(key, S, path, nd, scale, sign)  # noqa: E731
    j("dust.n", "n")
    j("dust.b19.d", "b19_dr4_native/median", 3, sign=True); j("dust.b19.s", "b19_dr4_native/mad_sigma", 3)
    j("dust.b19.ratio", "b19_dr4_native/scale", 2)
    j("dust.dr43.med", "dr4_minus_dr3_native/median", 3); j("dust.dr43.pct", "frac_changed_gt_0.02", 1, 100)
    j("dust.e23.n", "e23/n"); j("dust.e23.d", "e23/median", 3, sign=True); j("dust.e23.s", "e23/mad_sigma", 3)
    j("dust.e23.ratio", "e23/scale", 2)
    j("dust.gsp.d", "gsp/median", 3, sign=True); j("dust.gsp.s", "gsp/mad_sigma", 3); j("dust.gsp.ratio", "gsp/scale", 2)
    j("dust.sfd.d", "sfd/median", 2, sign=True); j("dust.sfd.ratio", "sfd/scale", 2)
    G = "geometry/"
    j("dust.d.p05", G + "d_kpc_p05", 1); j("dust.d.med", G + "d_kpc_median", 1); j("dust.d.p95", G + "d_kpc_p95", 1)
    j("dust.z.med", G + "abs_z_pc_median", -1); j("dust.pct.b10", G + "pct_abs_b_lt_10", 0)
    j("dust.pct.beyond", G + "pct_beyond_e23", 0)
    P = "pl/"
    j("dust.pl.n", P + "minus_a1/n"); j("dust.pl.d", P + "minus_a1/median", 3, sign=True)
    j("dust.pl.s", P + "minus_a1/mad_sigma", 3); j("dust.pl.formal", P + "ebv_formal_err_median", 3)
    j("dust.pl.corr", P + "corr_a1", 2); j("dust.pl.rgsp", P + "resid_corr_gsp", 2)
    j("dust.pl.mu.d", P + "mu_minus_dr4/median", 2, sign=True); j("dust.pl.mu.s", P + "mu_minus_dr4/mad_sigma", 2)
    j("dust.pl.dpct", P + "dist_frac_pct", 0); j("dust.pl.nb", P + "n_bands_median", 0)
    j("dust.pl.e23.n", P + "minus_e23/n"); j("dust.pl.e23.s", P + "minus_e23/mad_sigma", 3)
    c = from_code
    c("c.dust.b19", 0.884, C, r"B19_TO_EBV = 0\.884", 3, note="Bayestar19 usage docs: E(B-V) = 0.884 x Bayestar19 value")
    c("c.dust.ebprp", 1.339, C, r"EBPRP_PER_EBV = 1\.339", 3, note="Casagrande & VandenBerg 2018: 3.374 - 2.035")
    c("c.dust.e23max", 1.25, C, r"E23_MAX_PC = 1250\.0", 2, note="kpc")
    c("c.dust.e23av", 2.8, C, r"E23_TO_EBV = 2\.8 / 3\.1", 1, note="Edenhofer+2024 Sect. 7: A_V = 2.8 x ZGR23 map value")
    c("c.dust.minbands", 4, C, r"min_bands: int = 4")
    c("c.dust.thresh", 0.02, C, r"b19_dr3_p50\) > 0\.02", 2)
    c("c.dust.b10", 10, C, r"np\.abs\(t\.b\) < 10", note="deg")
    c("c.dust.nbin", 8, C, r"NBIN = 8 ")
    V = "vs_distance/"                     # trends with DR4 distance (equal-count bins; near = first, far = last)
    for tag, k in (("b19", "b19_dr4_native"), ("e23", "e23"), ("gsp", "gsp"), ("sfd", "sfd"), ("pl", "pl"),
                   ("plmu", "mu_pl")):
        nd = 2 if tag in ("sfd", "plmu") else 3
        j(f"dust.vd.{tag}.rho", V + f"{k}/spearman", 2, sign=True)
        for end in ("near", "far"):
            j(f"dust.vd.{tag}.{end}.d", V + f"{k}/{end}/d_kpc", 1)
            j(f"dust.vd.{tag}.{end}.med", V + f"{k}/{end}/median", nd, sign=True)
            j(f"dust.vd.{tag}.{end}.s", V + f"{k}/{end}/mad_sigma", nd)
    # the parallax signal-to-noise at which a DR4 distance modulus is as uncertain as the P-L one, and the
    # distance where a star with this sample's median DR4 parallax error reaches it
    derived("d.dust.pl.poe", lambda sd: (5 / np.log(10)) / sd, ["dust.pl.mu.s"], "(5 / ln 10) / a", 0)
    derived("d.dust.pl.dcross", lambda sd, e: 1.0 / ((5 / np.log(10)) / sd * e * 1e-3), ["dust.pl.mu.s", "e4.med"],
            "1 / [((5 / ln 10) / a) (b / 1000)] kpc", 0)


def define_review() -> None:
    """Robustness checks requested in review (scripts/exp4_review.py -> results/exp4_review.json)."""
    S, C = "results/exp4_review.json", "scripts/exp4_review.py"
    j = lambda key, path, nd=None, scale=1.0, sign=False: from_json(key, S, path, nd, scale, sign)  # noqa: E731
    d = derived
    from_code("c.rev.equiv", 0.01, C, r"EQUIV = 0\.01 ", 2, note="mag")
    j("rev.B", "B")
    for ns in (4, 8):
        j(f"rev.npix{ns}", f"n_pix_nside{ns}")
    for r in ("DR3", "DR4"):
        j(f"rev.ml.{r.lower()}.Ks", f"paired/ml_Ks/{r}", 3)
    d("d.rev.ml.Ks", lambda a, b: a - b, ["rev.ml.dr4.Ks", "rev.ml.dr3.Ks"], "a - b", 3, sign=True)
    # Intervals and tests use the ML estimator throughout (ML point + centred bootstrap quantile), since the
    # bootstrap resamples that estimator; the PyMC - ML point difference is reported separately (d.rev.est.*).
    up = lambda x, nd=3: float(np.ceil(x * 10**nd - 1e-9) / 10**nd)  # noqa: E731  enclosing bounds round up
    nb = len(BANDS)
    for b in BANDS:
        j(f"rev.ml.d.{b}", f"paired/star/{b}/dM0", 3, sign=True)          # ML point (same in every scheme)
        j(f"rev.ml.da.{b}", f"paired/star/{b}/dalpha", 3, sign=True)
        d(f"d.rev.est.{b}", lambda a, m: a - m, [f"d.M0.{b}", f"rev.ml.d.{b}"], "a - b", 3, sign=True)
    d("d.rev.est.absmax", lambda *x: max(abs(v) for v in x), [f"d.rev.est.{b}" for b in BANDS], "max |x|", 3)
    d("d.rev.est.ir", lambda *x: max(abs(v) for v in x), [f"d.rev.est.{b}" for b in IR], "max |x| over J-W2", 3)
    assert all(abs(R.raw(f"rev.ml.d.{b}") - R.raw("rev.ml.d.Ks")) < 0.002 for b in IR), \
        "text says the ML differences are close to the Ks value in every band from J to W2"
    for sch in ("star", "hpx4", "hpx8"):
        P = f"paired/{sch}/"
        j(f"rev.p.{sch}.nvalid", P + "n_valid")
        for b in BANDS:
            k = f"rev.p.{sch}.{b}"
            j(f"{k}.sd", P + f"{b}/dM0_sd", 3); j(f"{k}.asd", P + f"{b}/dalpha_sd", 3)
            j(f"{k}.sd3", P + f"{b}/M0_dr3_sd", 3); j(f"{k}.sd4", P + f"{b}/M0_dr4_sd", 3)
            for q in ("2.5", "5", "95", "97.5"):
                j(f"{k}.dev{q}", P + f"{b}/dM0_dev{q}", 4, sign=True)
        sds = [f"rev.p.{sch}.{b}.sd" for b in BANDS]
        mls = [f"rev.ml.d.{b}" for b in BANDS]
        d(f"d.rev.{sch}.sd.min", lambda *x: min(x), sds, "min x", 3)
        d(f"d.rev.{sch}.sd.max", lambda *x: max(x), sds, "max x", 3)
        d(f"d.rev.{sch}.Ks.nsig", lambda a, s: abs(a) / s, ["rev.ml.d.Ks", f"rev.p.{sch}.Ks.sd"], "|a| / b", 1)
        d(f"d.rev.{sch}.i.nsig", lambda a, s: abs(a) / s, ["rev.ml.d.i", f"rev.p.{sch}.i.sd"], "|a| / b", 1)
        d(f"d.rev.{sch}.nsig.max", lambda *x, nb=nb: max(abs(a) / s for a, s in zip(x[:nb], x[nb:], strict=True)),
          mls + sds, "max_j |dM0_j(ML)| / sd_j", 1)
        # equivalence within +-m (two one-sided tests at 5%): ML 90% interval dM0 + [dev5, dev95] inside +-m
        deps = mls + [f"rev.p.{sch}.{b}.dev5" for b in BANDS] + [f"rev.p.{sch}.{b}.dev95" for b in BANDS] + \
            ["c.rev.equiv"]
        d(f"d.rev.{sch}.nequiv", lambda *x, nb=nb: sum(-x[-1] < x[i] + x[nb + i] and x[i] + x[2 * nb + i] < x[-1]
                                                        for i in range(nb)),
          deps, "count_j of -m < dM0_j + dev5_j and dM0_j + dev95_j < m (ML)", as_int=True)
        d(f"d.rev.{sch}.alpha.Ks.nsig", lambda a, s: abs(a) / s, ["rev.ml.da.Ks", f"rev.p.{sch}.Ks.asd"],
          "|a| / b (ML)", 1)
        d(f"d.rev.{sch}.alpha.nsig.min", lambda *x, nb=nb: min(abs(a) / s for a, s in zip(x[:nb], x[nb:], strict=True)),
          [f"rev.ml.da.{b}" for b in BANDS] + [f"rev.p.{sch}.{b}.asd" for b in BANDS], "min_j |dalpha_j| / sd_j (ML)", 1)
        # smallest margin m enclosing every ML 90% interval (all bands; J-W2), rounded up
        for tag, bl in (("all", BANDS), ("ir", IR)):
            n = len(bl)
            d(f"d.rev.{sch}.margin.{tag}",
              lambda *x, n=n: up(max(max(abs(x[i] + x[n + i]), abs(x[i] + x[2 * n + i])) for i in range(n))),
              [f"rev.ml.d.{b}" for b in bl] + [f"rev.p.{sch}.{b}.dev5" for b in bl] +
              [f"rev.p.{sch}.{b}.dev95" for b in bl], "ceil_0.001 max_j max |dM0_j + dev_j| (ML; dev5, dev95)", 3)
    # quoted margins: enclose the per-band ML 90% intervals for both block sizes (nside 4 and 8)
    for tag in ("all", "ir"):
        d(f"d.rev.margin.{tag}", lambda a, b: max(a, b), [f"d.rev.hpx4.margin.{tag}", f"d.rev.hpx8.margin.{tag}"],
          "max(a, b)", 3)
    # the text says the PyMC point differences also lie inside the quoted block-bootstrap margins
    for tag, bl in (("all", BANDS), ("ir", IR)):
        m = R.raw(f"d.rev.margin.{tag}")
        assert all(abs(R.raw(f"d.M0.{b}")) <= m for b in bl), f"a PyMC dM0 lies outside margin.{tag} = {m}"
    d("d.rev.ml.off", lambda a, b, c, e: max(abs(a - b), abs(c - e)),
      ["rev.ml.dr3.Ks", "pl.dr3z5.Ks.M0", "rev.ml.dr4.Ks", "pl.dr4bias.Ks.M0"], "max(|a - b|, |c - d|)", 3)
    d("d.rev.Ks.lo", lambda a, q: a + q, ["rev.ml.d.Ks", "rev.p.hpx4.Ks.dev2.5"], "a + b (ML)", 3, sign=True)
    d("d.rev.Ks.hi", lambda a, q: a + q, ["rev.ml.d.Ks", "rev.p.hpx4.Ks.dev97.5"], "a + b (ML)", 3, sign=True)
    # block resampling's effect on the absolute Ks zero point: ML block vs ML star bootstrap (same estimator)
    d("d.rev.M0sd.block", lambda a, b: a / b, ["rev.p.hpx4.Ks.sd4", "rev.p.star.Ks.sd4"], "a / b (ML)", 2)
    # the text names only the i band as smaller in the ML fit than in PyMC
    assert abs(R.raw("rev.ml.d.i")) < abs(R.raw("d.M0.i")), "text says the ML i-band difference is the smaller one"
    assert R.raw("d.rev.M0sd.block") < 1.2, "text says block resampling adds little to the Ks zero-point uncertainty"
    assert R.raw("rev.p.star.Ks.sd4") > R.raw("pl.dr4bias.Ks.M0sd"), "text says both ML bootstraps exceed the PyMC sd"
    # common-mode residual
    T = "tau/"
    for r in ("DR3", "DR4"):
        t = r.lower()
        j(f"rev.tau.{t}", T + f"{r}/tau", 2); j(f"rev.tau.{t}.dlnl", T + f"{r}/dlnL", -2)
        j(f"rev.tau.{t}.sks", T + f"{r}/s_Ks_tau", 3); j(f"rev.tau.{t}.sksb", T + f"{r}/s_Ks_base", 3)
        j(f"rev.tau.{t}.smean", T + f"{r}/s_mean_tau", 2); j(f"rev.tau.{t}.smeanb", T + f"{r}/s_mean_base", 2)
        j(f"rev.tau.{t}.dm0max", T + f"{r}/dM0_absmax", 2); j(f"rev.tau.{t}.fj", T + f"{r}/f_joint_uas", 0)
        j(f"rev.tau.{t}.tj", T + f"{r}/tau_joint", 2)
    j("rev.tau.dm0ks", T + "dM0_Ks_dr43", 3, sign=True); j("rev.tau.dm0max", T + "dM0_absmax_dr43", 3)
    j("rev.tau.dalks", T + "dalpha_Ks_dr43", 2, sign=True); j("rev.tau.dalksb", T + "dalpha_Ks_dr43_base", 2, sign=True)
    j("rev.tau.sdiff", T + "s_absmax_dr43", 4)
    assert R.raw("rev.tau.dalks") > 0 and R.raw("rev.tau.dalksb") > 0, "text says the Ks slope difference persists with tau"
    j("rev.tau.chg", T + "dM0_dr43_change_absmax", 3)
    j("rev.tau.i.base", T + "dM0_i_dr43_base", 3, sign=True); j("rev.tau.i.tau", T + "dM0_i_dr43_tau", 3, sign=True)
    d("d.rev.tau.dm0max", lambda a, b: max(a, b), ["rev.tau.dr3.dm0max", "rev.tau.dr4.dm0max"], "max(a, b)", 2)
    t43 = _json(S)["tau"]["dM0_dr43_tau"]
    assert max(t43) - min(t43) < 0.0005, "text says the tau-model release differences agree across bands to <0.001 mag"
    R.add("rev.tau.spread", max(t43) - min(t43), num(max(t43) - min(t43), 3), "json", S,
          "tau/dM0_dr43_tau (max - min over bands)")
    # Wesenheit
    W = "wesenheit/"
    for lab in ("ccm", "cv18"):
        j(f"rev.wg.rw.{lab}", W + f"{lab}/R_W", 2, sign=True)
        j(f"rev.wg.dm0.{lab}", W + f"{lab}/dM0", 3, sign=True); j(f"rev.wg.dal.{lab}", W + f"{lab}/dalpha", 2, sign=True)
    j("rev.wg.ebv", W + "ebv_mean", 2); j("rev.wg.err", W + "mag_err", 3)
    for lab in ("R0", "cv18"):                       # absolute ML W_G calibration (R0: R_W = 0 baseline)
        j(f"rev.wg.m0.{lab.lower()}", W + f"{lab}/M0", 3); j(f"rev.wg.al.{lab.lower()}", W + f"{lab}/alpha", 2, sign=True)
    # cross-match ambiguity
    X = "xmatch/"
    j("rev.xm.n", X + "n_amb"); j("rev.xm.dgmin", X + "dG_next_min", 1); j("rev.xm.dgmed", X + "dG_next_med", 1)
    j("rev.xm.ndg2", X + "n_dG_lt2"); j("rev.xm.kept", X + "n_kept"); j("rev.xm.n3", X + "n_cand_ge3")
    j("rev.xm.dm0ks", X + "dM0_Ks_dr4", 3, sign=True); j("rev.xm.dm0max4", X + "dM0_absmax_dr4", 3)
    j("rev.xm.dm0max3", X + "dM0_absmax_dr3", 3); j("rev.xm.dr43", X + "dM0_Ks_dr43", 3, sign=True)
    # excess estimator
    E = "excess/"
    for tag, lab in (("dsall", "dsct_all"), ("dsclean", "dsct_clean"), ("dsbright", "dsct_bright"),
                     ("ctall", "ctrl_all"), ("ctclean", "ctrl_clean"), ("ctbright", "ctrl_bright"),
                     ("dshpx", "dsct_all_hpx8"), ("mgc", "ctrl_match_gc"), ("mgce", "ctrl_match_gce")):
        j(f"rev.ex.{tag}", E + f"{lab}/exc", 0)
        j(f"rev.ex.{tag}.lo", E + f"{lab}/lo95", 0); j(f"rev.ex.{tag}.hi", E + f"{lab}/hi95", 0)
        j(f"rev.ex.{tag}.n", E + f"{lab}/n")
    j("rev.ex.mgc.nu", E + "ctrl_match_gc/n_unique")
    j("rev.ex.mgc.nds", E + "ctrl_match_gc/n_dsct"); j("rev.ex.mgc.nexcl", E + "ctrl_match_gc/n_excluded_bright")
    j("rev.ex.mgc.nexclf", E + "ctrl_match_gc/n_excluded_faint")
    j("rev.ex.mgc.nnest", E + "ctrl_match_gc/n_not_nested")
    for k, col in (("e3", "e3"), ("e4", "e4")):
        j(f"rev.ex.smd.{k}.before", E + f"ctrl_match_gc/smd_before/{col}", 2, sign=True)
        j(f"rev.ex.smd.{k}.after", E + f"ctrl_match_gc/smd_after/{col}", 2, sign=True)
    for tag, lab in (("mgc", "ctrl_match_gc"), ("mgce", "ctrl_match_gce")):
        j(f"rev.ex.{tag}.d", E + f"{lab}/diff", 1, sign=True)
        j(f"rev.ex.{tag}.dlo", E + f"{lab}/diff_lo95", 1, sign=True)
        j(f"rev.ex.{tag}.dhi", E + f"{lab}/diff_hi95", 1, sign=True)
    # largest pulsator-minus-matched-control difference either pooled interval allows, as % of that control's excess
    d("d.rev.ex.diffpct", lambda a, b, x, c, e, y: 100 * max(max(abs(a), abs(b)) / x, max(abs(c), abs(e)) / y),
      ["rev.ex.mgc.dlo", "rev.ex.mgc.dhi", "rev.ex.mgc", "rev.ex.mgce.dlo", "rev.ex.mgce.dhi", "rev.ex.mgce"],
      "100 max(max(|a|, |b|) / c, max(|d|, |e|) / f)", 0)
    assert all(R.raw(f"rev.ex.{t}.dlo") < 0 < R.raw(f"rev.ex.{t}.dhi") for t in ("mgc", "mgce")), \
        "text says both pooled matched differences are consistent with 0"
    for tag, lab in (("bright", "bright_diff"), ("all", "all_diff")):
        j(f"rev.ex.{tag}.d", E + f"{lab}/diff", 1, sign=True)       # 1 decimal: a bound near 0 keeps its sign
        j(f"rev.ex.{tag}.dlo", E + f"{lab}/lo95", 2 if tag == "bright" else 1, sign=True)   # near 0: keep the sign
        j(f"rev.ex.{tag}.dhi", E + f"{lab}/hi95", 1, sign=True)
    j("rev.ex.bm", E + "bright_match/exc", 0); j("rev.ex.bm.n", E + "bright_match/n")
    j("rev.ex.bm.nu", E + "bright_match/n_unique")
    j("rev.ex.bs", E + "dsct_bright_shared/exc", 0); j("rev.ex.bs.n", E + "dsct_bright_shared/n")
    j("rev.ex.bs.lo", E + "dsct_bright_shared/lo95", 0); j("rev.ex.bs.hi", E + "dsct_bright_shared/hi95", 0)
    j("rev.ex.bs.nexcl", E + "dsct_bright_shared/n_excluded")
    for k, col in (("g", "g_mag"), ("c", "bp_rp")):
        j(f"rev.ex.bm.smd.{k}.before", E + f"bright_match/smd_before/{col}", 2, sign=True)
        j(f"rev.ex.bm.smd.{k}.after", E + f"bright_match/smd_after/{col}", 2, sign=True)
    j("rev.ex.bm.lo", E + "bright_match/lo95", 0); j("rev.ex.bm.hi", E + "bright_match/hi95", 0)
    j("rev.ex.bm.d", E + "bright_match/diff", 1, sign=True)
    j("rev.ex.bm.dlo", E + "bright_match/diff_lo95", 1, sign=True)
    j("rev.ex.bm.dhi", E + "bright_match/diff_hi95", 1, sign=True)
    assert R.raw("rev.ex.bm.dlo") < 0 < R.raw("rev.ex.bm.dhi"), "text says the matched bright difference is consistent with 0"
    assert abs(R.raw("rev.ex.bright.dlo")) < 1, "text says the unadjusted bright interval's lower bound is essentially 0"
    j("rev.ex.cov.n", E + "match_coverage/nsim"); j("rev.ex.cov.B", E + "match_coverage/B")
    j("rev.ex.cov.pct", E + "match_coverage/coverage", 0, scale=100)
    assert 0.95 <= R.raw("rev.ex.cov.pct") / 100 <= 0.99, "text says the matched interval is slightly conservative"
    for k, c in (("g", "g_mag"), ("c", "bp_rp")):
        j(f"rev.ex.smd.{k}.before", E + f"ctrl_match_gc/smd_before/{c}", 2, sign=True)
        j(f"rev.ex.smd.{k}.after", E + f"ctrl_match_gc/smd_after/{c}", 2, sign=True)
    sims = _json(S)["excess"]["sim"]
    for i, sm in enumerate(sims):
        f = int(sm["f_true"])
        R.add(f"rev.sim.{f}.f", f, integer(f), "json", S, f"excess/sim/{i}/f_true")
        for q in ("median", "p16", "p84"):
            nd, sg = (1, True) if f == 0 else (0, False)
            R.add(f"rev.sim.{f}.{q}", float(sm[q]), num(float(sm[q]), nd, sg), "json", S, f"excess/sim/{i}/{q}")
    # metallicity
    F = "feh/"
    j("rev.feh.n", F + "n")
    for k, c in (("c", "bp_rp"), ("e", "ebv"), ("p", "logp"), ("t", "teff"), ("z", "feh")):
        j(f"rev.feh.rho.{k}", F + f"corr/{c}/rho", 2, sign=True)
    j("rev.feh.p.p", F + "corr/logp/p", 2)
    j("rev.feh.lam.lamost", F + "lambda_lamost", 2); j("rev.feh.lam.xp", F + "lambda_xp_calib", 2)
    j("rev.feh.lamost.err", F + "lamost_err_rms", 2); j("rev.feh.lamost.sd", F + "lamost_sd", 2)
    d("d.rev.feh.lamost.pct", lambda lam: 100 * (1 - lam), ["rev.feh.lam.lamost"], "100 (1 - a)", 0)
    j("rev.feh.lam.lamost.c", F + "lambda_lamost_cond", 2); j("rev.feh.lam.xp.c", F + "lambda_xp_calib_cond", 2)
    j("rev.feh.lamost.sd.c", F + "lamost_sd_cond", 2)
    d("d.rev.feh.lamost.pct.c", lambda lam: 100 * (1 - lam), ["rev.feh.lam.lamost.c"], "100 (1 - a)", 0)
    c = from_code
    c("c.rev.k", 3, C, r"K_MATCH = 3 ", note="control stars per delta Sct star")
    c("c.rev.cov.ns", 300, C, r"def matched_coverage\(nsim, B, rng, n_s=300, n_c=4000\)", note="simulated pulsators")
    c("c.rev.cv18.G", 2.740, C, r'"G": 2\.740', 3); c("c.rev.cv18.BP", 3.374, C, r'"BP": 3\.374', 3)
    c("c.rev.cv18.RP", 2.035, C, r'"RP": 2\.035', 3)
    c("c.rev.nside.lo", 4, C, r"NSIDES = \(4, 8\)"); c("c.rev.nside.hi", 8, C, r"NSIDES = \(4, 8\)")


def define_runtime() -> None:
    """Model size and the wall-clock time of the full-sample fits (results/m0_parallax_fits.json, field sec:
    model build, compilation and sampling, as timed by scripts/fit_parallax.py)."""
    F = "results/m0_parallax_fits.json"
    std = {"dr3raw": "DR3 raw", "dr3z5": "DR3 Z5", "dr4raw": "DR4 raw", "dr4bias": "DR4 bias"}
    off = {"dr3z5dplx": "DR3 Z5 + dplx", "dr4biasdplx": "DR4 bias + dplx"}
    for tag, case in {**std, **off}.items():
        from_json(f"rt.{tag}.sec", F, f"{case}/sec", 0)
    for name, grp in (("std", std), ("dplx", off)):
        keys = [f"rt.{t}.sec" for t in grp]
        derived(f"d.rt.{name}.min", lambda *x: min(x), keys, "min x", 0)
        derived(f"d.rt.{name}.max", lambda *x: max(x), keys, "max x", 0)
    # mu_i and E(B-V)_i per star, plus M0_j, alpha_j and s_j per band
    derived("d.npar", lambda n, nb: 2 * n + 3 * nb, ["n.fit", "n.bands"], "2 a + 3 b", as_int=True)
    from_code("c.cores", 1, "scripts/model.py", r"cores=chains", note="one CPU core per chain")


def define_review2() -> None:
    """Valency Review 2 checks (scripts/exp5_mcmc.py -> results/exp5_mcmc.json;
    scripts/exp5_review2.py -> results/exp5_review2.json)."""
    M, E = "results/exp5_mcmc.json", "results/exp5_review2.json"
    jm = lambda key, path, nd=None, scale=1.0, sign=False: from_json(key, M, path, nd, scale, sign)  # noqa: E731
    je = lambda key, path, nd=None, scale=1.0, sign=False: from_json(key, E, path, nd, scale, sign)  # noqa: E731
    d = derived
    mj, ej = _json(M), _json(E)

    # --- W1: LSST saturation distances ---
    je("r2.lsst.r1kpc", "lsst_saturation/r_at_1kpc_P0_E0", 1)
    je("r2.lsst.dsat.p0", "lsst_saturation/d_sat_kpc_P0_E0", 1)
    je("r2.lsst.dsat.pmin", "lsst_saturation/by_period_E0/d_sat_Pmin_kpc", 1)
    je("r2.lsst.dsat.p05", "lsst_saturation/by_period_E0/d_sat_Pp05_kpc", 1)
    je("r2.lsst.dsat.p95", "lsst_saturation/by_period_E0/d_sat_Pp95_kpc", 1)
    je("r2.lsst.dsat.pmax", "lsst_saturation/by_period_E0/d_sat_Pmax_kpc", 1)
    je("r2.lsst.per.p05", "lsst_saturation/by_period_E0/P_p05_h", 2)
    je("r2.lsst.per.p95", "lsst_saturation/by_period_E0/P_p95_h", 2)
    je("r2.lsst.dsat.emed", "lsst_saturation/by_ebv_P0/d_sat_ebv_med_kpc", 1)
    je("r2.lsst.dsat.ep95", "lsst_saturation/by_ebv_P0/d_sat_ebv_p95_kpc", 1)
    je("r2.lsst.dsat.e1", "lsst_saturation/by_ebv_P0/d_sat_ebv_1p0_kpc", 1)
    je("r2.lsst.ebv.p95", "lsst_saturation/by_ebv_P0/ebv_p95", 2)
    je("r2.lsst.nr", "lsst_saturation/sample_rmag/n_with_r")
    je("r2.lsst.nsat", "lsst_saturation/sample_rmag/n_sat_lt16")
    je("r2.lsst.nunsat", "lsst_saturation/sample_rmag/n_unsat_ge16")
    je("r2.lsst.pctsat", "lsst_saturation/sample_rmag/pct_sat_lt16", 1)
    je("r2.lsst.rmed", "lsst_saturation/sample_rmag/r_med", 1)
    je("r2.lsst.dsat.stmed", "lsst_saturation/sample_rmag/d_sat_star_med_kpc", 1)
    je("r2.lsst.dsat.stp05", "lsst_saturation/sample_rmag/d_sat_star_p05_kpc", 1)
    je("r2.lsst.dsat.stp95", "lsst_saturation/sample_rmag/d_sat_star_p95_kpc", 1)

    # --- W2 & W10: Exact parallax-space ML, direct PyMC block bootstrap, coverage sim, and error-model margins ---
    je("r2.B", "B")
    jm("r2.Bpymc", "pymc_block_boot/B")
    je("r2.ex.maxdiff.all", "exact_paired/point_vs_pymc/max_abs_dM0_all", 4)
    je("r2.ex.maxdiff.ir", "exact_paired/point_vs_pymc/max_abs_dM0_ir", 4)
    je("r2.ex.dM0.Ks", "exact_paired/point_vs_pymc/dM0_Ks_exact", 3, sign=True)
    je("r2.ex.rmse50", "exact_paired/pymc_vs_exact_50draws/rmse_all", 4)
    je("r2.ex.rmse50.Ks", "exact_paired/pymc_vs_exact_50draws/rmse_Ks", 4)
    je("r2.ex.max50.all", "exact_paired/pymc_vs_exact_50draws/max_abs_all", 4)
    jm("r2.pymc.rhat", "pymc_block_boot/rhat_max", 3)
    jm("r2.pymc.margin.ir", "pymc_block_boot/margin_ir_90", 3)
    jm("r2.pymc.margin.all", "pymc_block_boot/margin_all_90", 3)
    jm("r2.pymc.Ks.sd", "pymc_block_boot/by_band/Ks/dM0_sd", 3)
    jm("r2.pymc.Ks.p2p5", "pymc_block_boot/by_band/Ks/dM0_p2.5", 3, sign=True)
    jm("r2.pymc.Ks.p97p5", "pymc_block_boot/by_band/Ks/dM0_p97.5", 3, sign=True)
    jm("r2.pymc.i.sd", "pymc_block_boot/by_band/i/dM0_sd", 3)
    jm("r2.pymc.i.p2p5", "pymc_block_boot/by_band/i/dM0_p2.5", 3, sign=True)
    jm("r2.pymc.i.p97p5", "pymc_block_boot/by_band/i/dM0_p97.5", 3, sign=True)
    jm("r2.pymc.Ks.sd4", "pymc_block_boot/by_band/Ks/M0_dr4_sd", 3)

    # ExactML nominal + floor15 + tau + tau_floor15 margins & Ks stats
    for tag, prefix in (
        ("nom", "exact_paired/nominal"),
        ("f15", "paired_error_models/floor15"),
        ("tau", "paired_error_models/tau"),
        ("tauf15", "paired_error_models/tau_floor15"),
    ):
        je(f"r2.em.{tag}.mir", f"{prefix}/margin_ir_90", 3)
        je(f"r2.em.{tag}.mall", f"{prefix}/margin_all_90", 3)
        je(f"r2.em.{tag}.Ks", f"{prefix}/hpx4/by_band/Ks/dM0", 3, sign=True)
        je(f"r2.em.{tag}.Ks.sd", f"{prefix}/hpx4/by_band/Ks/dM0_sd", 3)
        je(f"r2.em.{tag}.Ks.sdstar", f"{prefix}/star/by_band/Ks/dM0_sd", 3)
        je(f"r2.em.{tag}.Ks.sd8", f"{prefix}/hpx8/by_band/Ks/dM0_sd", 3)
        je(f"r2.em.{tag}.Ks.dev2p5", f"{prefix}/hpx4/by_band/Ks/dM0_dev2.5", 4, sign=True)
        je(f"r2.em.{tag}.Ks.dev97p5", f"{prefix}/hpx4/by_band/Ks/dM0_dev97.5", 4, sign=True)
        d(f"d.r2.em.{tag}.Ks.lo", lambda a, b: a + b, [f"r2.em.{tag}.Ks", f"r2.em.{tag}.Ks.dev2p5"], "a + b", 3, sign=True)
        d(f"d.r2.em.{tag}.Ks.hi", lambda a, b: a + b, [f"r2.em.{tag}.Ks", f"r2.em.{tag}.Ks.dev97p5"], "a + b", 3, sign=True)
        je(f"r2.em.{tag}.i", f"{prefix}/hpx4/by_band/i/dM0", 3, sign=True)
        je(f"r2.em.{tag}.i.sd", f"{prefix}/hpx4/by_band/i/dM0_sd", 3)
        je(f"r2.em.{tag}.nequiv.star", f"{prefix}/star/n_equiv_001")
        je(f"r2.em.{tag}.nequiv.hpx4", f"{prefix}/hpx4/n_equiv_001")
    d("d.r2.em.nom.i.nsig", lambda a, s: abs(a) / s, ["r2.em.nom.i", "r2.em.nom.i.sd"], "|a| / b", 1)
    # Coverage simulations (W2)
    for mkey, mtag in (("matched_spatial", "match"), ("misspec_tau_f15", "mis")):
        je(f"r2.cov.{mtag}.nsim", f"exact_paired/coverage_sim/{mkey}/n_sim")
        je(f"r2.cov.{mtag}.bias", f"exact_paired/coverage_sim/{mkey}/mean_bias_Ks", 4, sign=True)
        je(f"r2.cov.{mtag}.sdrat", f"exact_paired/coverage_sim/{mkey}/sd_ratio_Ks", 2)
        je(f"r2.cov.{mtag}.c90", f"exact_paired/coverage_sim/{mkey}/cov90_Ks", 0, scale=100)
        je(f"r2.cov.{mtag}.c95", f"exact_paired/coverage_sim/{mkey}/cov95_Ks", 0, scale=100)
        je(f"r2.cov.{mtag}.c90c", f"exact_paired/coverage_sim/{mkey}/cov90_centered_Ks", 0, scale=100)
        je(f"r2.cov.{mtag}.c95c", f"exact_paired/coverage_sim/{mkey}/cov95_centered_Ks", 0, scale=100)

    # --- W5: Free residual parallax offset sensitivity & simulations ---
    je("r2.dp.B", "free_dplx/B")
    for k, tag in (("baseline_flat_mu", "base"), ("tau_pop_mu", "pop")):
        P = f"free_dplx/real_data/{k}/hpx4/"
        je(f"r2.dp.{tag}.dr3", P + "dplx/dr3", 1, sign=True)
        je(f"r2.dp.{tag}.dr3sd", P + "dplx/dr3_sd", 1)
        je(f"r2.dp.{tag}.dr4", P + "dplx/dr4", 1, sign=True)
        je(f"r2.dp.{tag}.dr4sd", P + "dplx/dr4_sd", 1)
        je(f"r2.dp.{tag}.diff", P + "dplx/diff", 1, sign=True)
        je(f"r2.dp.{tag}.difflo", P + "dplx/diff_lo95", 1, sign=True)
        je(f"r2.dp.{tag}.diffhi", P + "dplx/diff_hi95", 1, sign=True)
        je(f"r2.dp.{tag}.dM0", P + "by_band/Ks/dM0", 3, sign=True)
        je(f"r2.dp.{tag}.dM0sd", P + "by_band/Ks/dM0_sd", 3)
        je(f"r2.dp.{tag}.dev2p5", P + "by_band/Ks/dM0_dev2.5", 4, sign=True)
        je(f"r2.dp.{tag}.dev97p5", P + "by_band/Ks/dM0_dev97.5", 4, sign=True)
        d(f"d.r2.dp.{tag}.lo", lambda a, b: a + b, [f"r2.dp.{tag}.dM0", f"r2.dp.{tag}.dev2p5"], "a + b", 3, sign=True)
        d(f"d.r2.dp.{tag}.hi", lambda a, b: a + b, [f"r2.dp.{tag}.dM0", f"r2.dp.{tag}.dev97p5"], "a + b", 3, sign=True)
    je("r2.dp.pt.tf.dr3", "free_dplx/real_data/point_checks/tau_flat_mu/dr3_dplx", 1, sign=True)
    je("r2.dp.pt.tf.dr4", "free_dplx/real_data/point_checks/tau_flat_mu/dr4_dplx", 1, sign=True)
    je("r2.dp.pt.popf15.dr3", "free_dplx/real_data/point_checks/tau_f15_pop_mu/dr3_dplx", 1, sign=True)
    je("r2.dp.pt.popf15.dr4", "free_dplx/real_data/point_checks/tau_f15_pop_mu/dr4_dplx", 1, sign=True)
    for sc, stag in (("indep_matched", "ind"), ("tau_to_indep", "ti"), ("tau_f15_to_indep", "tfi"),
                     ("tau_to_tau_flat", "tf"), ("tau_to_tau_pop", "tp"), ("tau_f15_to_tau_pop", "tfp")):
        for tr in ("0", "10", "25"):
            P = f"free_dplx/recovery_sims/{sc}/true_{tr}/"
            je(f"r2.dpsim.{stag}.{tr}.dr3", P + "dr3_med", 1, sign=True)
            je(f"r2.dpsim.{stag}.{tr}.dr4", P + "dr4_med", 1, sign=True)
            je(f"r2.dpsim.{stag}.{tr}.dM0", P + "dM0_Ks_med", 3, sign=True)

    # --- W6: Wang & Chen (2019) mid-IR extinction refit ---
    for b in ("W1", "W2", "W3"):
        jm(f"r2.wc19.R.{b}", f"mir_wangchen19/R_wc19/{b}", 3)
        j_b = BANDS.index(b)
        m4_wc = mj["mir_wangchen19"]["DR4"]["M0"][j_b]
        a4_wc = mj["mir_wangchen19"]["DR4"]["alpha"][j_b]
        s4_wc = mj["mir_wangchen19"]["DR4"]["sigma_int"][j_b]
        m3_wc = mj["mir_wangchen19"]["DR3"]["M0"][j_b]
        R.add(f"r2.wc19.{b}.M0", m4_wc, num(m4_wc, 3), "json", M, f"mir_wangchen19/DR4/M0[{j_b}]")
        R.add(f"r2.wc19.{b}.alpha", a4_wc, num(a4_wc, 3), "json", M, f"mir_wangchen19/DR4/alpha[{j_b}]")
        R.add(f"r2.wc19.{b}.s", s4_wc, num(s4_wc, 3), "json", M, f"mir_wangchen19/DR4/sigma_int[{j_b}]")
        R.add(f"r2.wc19.{b}.dr43", m4_wc - m3_wc, num(m4_wc - m3_wc, 3, sign=True), "json", M,
              f"mir_wangchen19 DR4-DR3 M0[{j_b}]")
        d(f"d.r2.wc19.{b}.dM0", lambda a, c: a - c, [f"r2.wc19.{b}.M0", f"pl.dr4bias.{b}.M0"], "a - b", 3, sign=True)
        d(f"d.r2.wc19.{b}.da", lambda a, c: a - c, [f"r2.wc19.{b}.alpha", f"pl.dr4bias.{b}.alpha"], "a - b", 3, sign=True)
        d(f"d.r2.wc19.{b}.ds", lambda a, c: a - c, [f"r2.wc19.{b}.s", f"pl.dr4bias.{b}.s"], "a - b", 4, sign=True)
    gk_max = max(abs(mj["mir_wangchen19"]["DR4"]["M0"][BANDS.index(b)] - R.raw(f"pl.dr4bias.{b}.M0")) for b in BANDS[:8])
    R.add("r2.wc19.gkmax", gk_max, num(gk_max, 4), "json", M, "max|mir_wangchen19 DR4 M0 - baseline| over g-Ks")

    # --- W7: Bayestar19 scale harmonization ---
    je("r2.b19.dr3.med", "dust_harmonized/a1_vs_b19_dr3_native/median", 3, sign=True)
    je("r2.b19.dr3.ratio", "dust_harmonized/a1_vs_b19_dr3_native/ratio", 2)
    je("r2.b19.h.e23.ratio", "dust_harmonized/harmonized_0884_comparisons/e23/ratio", 2)
    je("r2.b19.h.e23.med", "dust_harmonized/harmonized_0884_comparisons/e23/median", 3, sign=True)
    je("r2.b19.h.gsp.ratio", "dust_harmonized/harmonized_0884_comparisons/gsp/ratio", 2)
    je("r2.b19.h.dM0.max", "dust_harmonized/refit_0884_dM0_absmax", 3)
    je("r2.b19.h.dr43.Ks", "dust_harmonized/refit_0884_dr43_Ks", 3, sign=True)
    for b in ("g", "r", "i", "Ks", "W1", "W3"):
        je(f"r2.b19.h.{b}.dM0", f"dust_harmonized/refit_0884_shifts_dr4/{b}/dM0", 3, sign=True)
        je(f"r2.b19.h.{b}.da", f"dust_harmonized/refit_0884_shifts_dr4/{b}/dalpha", 3, sign=True)
        je(f"r2.b19.g19.{b}.dM0", f"dust_harmonized/refit_g19_native_shifts_dr4/{b}/dM0", 3, sign=True)
    je("r2.b19.g19.max", "dust_harmonized/refit_g19_native_dM0_absmax", 3)

    # --- W8: Full ArviZ NUTS diagnostics ---
    dg = mj["diagnostics"]
    fixed_keys = [k for k in dg if "dplx" not in k]
    orth_keys = [k for k in dg if "(orth)" in k]
    reported_fixed_dr4 = [k for k in fixed_keys if not k.startswith("DR3")]
    R.add("r2.diag.fix.rhat", max(dg[k]["diag"]["rhat_max"] for k in fixed_keys),
          num(max(dg[k]["diag"]["rhat_max"] for k in fixed_keys), 3), "json", M, "max rhat over all fixed-offset fits")
    R.add("r2.diag.fix.latrhat", max(dg[k]["diag"]["latent"]["rhat_max"] for k in fixed_keys),
          num(max(dg[k]["diag"]["latent"]["rhat_max"] for k in fixed_keys), 3), "json", M, "max latent rhat over all fixed-offset fits")
    R.add("r2.diag.fix.essb", min(dg[k]["diag"]["ess_bulk_min"] for k in fixed_keys),
          integer(round(min(dg[k]["diag"]["ess_bulk_min"] for k in fixed_keys))), "json", M, "min ess_bulk over all fixed-offset fits")
    R.add("r2.diag.fix.esst", min(dg[k]["diag"]["ess_tail_min"] for k in fixed_keys),
          integer(round(min(dg[k]["diag"]["ess_tail_min"] for k in fixed_keys))), "json", M, "min ess_tail over all fixed-offset fits")
    R.add("r2.diag.dr4.essb", min(dg[k]["diag"]["ess_bulk_min"] for k in reported_fixed_dr4),
          integer(round(min(dg[k]["diag"]["ess_bulk_min"] for k in reported_fixed_dr4))), "json", M, "min ess_bulk over all DR4 fixed-offset fits")
    R.add("r2.diag.dr4.esst", min(dg[k]["diag"]["ess_tail_min"] for k in reported_fixed_dr4),
          integer(round(min(dg[k]["diag"]["ess_tail_min"] for k in reported_fixed_dr4))), "json", M, "min ess_tail over all DR4 fixed-offset fits")
    R.add("r2.diag.div.tot", sum(dg[k]["diag"]["divergences"] for k in fixed_keys + orth_keys),
          integer(sum(dg[k]["diag"]["divergences"] for k in fixed_keys + orth_keys)), "json", M, "sum divergences over reported fits")
    R.add("r2.diag.td.tot", sum(dg[k]["diag"]["max_treedepth_count"] for k in fixed_keys + orth_keys),
          integer(sum(dg[k]["diag"]["max_treedepth_count"] for k in fixed_keys + orth_keys)), "json", M, "sum max_treedepth over reported fits")
    R.add("r2.diag.orth.rhat", max(dg[k]["diag"]["rhat_max"] for k in orth_keys),
          num(max(dg[k]["diag"]["rhat_max"] for k in orth_keys), 3), "json", M, "max rhat over orthogonalized dplx fits")
    R.add("r2.diag.orth.esst", min(dg[k]["diag"]["ess_tail_min"] for k in orth_keys),
          integer(round(min(dg[k]["diag"]["ess_tail_min"] for k in orth_keys))), "json", M, "min ess_tail over orthogonalized dplx fits")
    jm("r2.diag.orig4.rhat", "diagnostics/DR4 bias + dplx (orig)/diag/rhat_max", 3)
    R.add("r2.diag.orig4.essb", dg["DR4 bias + dplx (orig)"]["diag"]["ess_bulk_min"],
          integer(round(dg["DR4 bias + dplx (orig)"]["diag"]["ess_bulk_min"])), "json", M, "DR4 bias+dplx (orig) ess_bulk_min")
    R.add("r2.diag.orig4.esst", dg["DR4 bias + dplx (orig)"]["diag"]["ess_tail_min"],
          integer(round(dg["DR4 bias + dplx (orig)"]["diag"]["ess_tail_min"])), "json", M, "DR4 bias+dplx (orig) ess_tail_min")
    R.add("r2.diag.orth3.essb", dg["DR3 Z5 + dplx (orth)"]["diag"]["ess_bulk_min"],
          integer(round(dg["DR3 Z5 + dplx (orth)"]["diag"]["ess_bulk_min"])), "json", M, "DR3 Z5+dplx (orth) ess_bulk_min")
    R.add("r2.diag.orth4.essb", dg["DR4 bias + dplx (orth)"]["diag"]["ess_bulk_min"],
          integer(round(dg["DR4 bias + dplx (orth)"]["diag"]["ess_bulk_min"])), "json", M, "DR4 bias+dplx (orth) ess_bulk_min")
    jm("r2.diag.orth4.dplx", "diagnostics/DR4 bias + dplx (orth)/dplx_uas", 1, sign=True)
    jm("r2.diag.orth4.dplxsd", "diagnostics/DR4 bias + dplx (orth)/dplx_sd_uas", 1)
    jm("r2.diag.orth3.dplx", "diagnostics/DR3 Z5 + dplx (orth)/dplx_uas", 1, sign=True)
    jm("r2.diag.orth3.dplxsd", "diagnostics/DR3 Z5 + dplx (orth)/dplx_sd_uas", 1)
    R.add("r2.diag.orth4.M0Ks", dg["DR4 bias + dplx (orth)"]["M0"][BANDS.index("Ks")],
          num(dg["DR4 bias + dplx (orth)"]["M0"][BANDS.index("Ks")], 3), "json", M, "DR4 bias+dplx (orth) M0_Ks")
    R.add("r2.diag.orth3.M0Ks", dg["DR3 Z5 + dplx (orth)"]["M0"][BANDS.index("Ks")],
          num(dg["DR3 Z5 + dplx (orth)"]["M0"][BANDS.index("Ks")], 3), "json", M, "DR3 Z5+dplx (orth) M0_Ks")

    # --- W9: Metallicity error-model, EIV, and spatial-block robustness ---
    jks = BANDS.index("Ks")
    for k, tag in (("lamost_f15", "lf15"), ("xp_same_f15", "xsf15"), ("xp_all_f15", "xaf15"),
                   ("lamost_tau", "ltau"), ("xp_same_tau", "xstau"), ("xp_all_tau", "xatau"),
                   ("lamost_eiv_f0", "leiv0"), ("lamost_eiv_f15", "leiv15"), ("lamost_eiv_tau", "leivtau")):
        fp = mj["feh_pymc"][k]
        bks, bks_sd = fp["beta"][jks], fp["beta_sd"][jks]
        R.add(f"r2.feh.{tag}.Ks", bks, num(bks, 3, sign=True), "json", M, f"feh_pymc/{k}/beta[Ks]")
        R.add(f"r2.feh.{tag}.Kssd", bks_sd, num(bks_sd, 3), "json", M, f"feh_pymc/{k}/beta_sd[Ks]")
        d(f"d.r2.feh.{tag}.nsig", lambda a, s: abs(a) / s, [f"r2.feh.{tag}.Ks", f"r2.feh.{tag}.Kssd"], "|a| / b", 1)
        jm(f"r2.feh.{tag}.ir", f"feh_pymc/{k}/beta_ir_mean", 3, sign=True)
        jm(f"r2.feh.{tag}.irsd", f"feh_pymc/{k}/beta_ir_sd", 3)
        jm(f"r2.feh.{tag}.opt", f"feh_pymc/{k}/beta_opt_mean", 3, sign=True)
        jm(f"r2.feh.{tag}.optsd", f"feh_pymc/{k}/beta_opt_sd", 3)
        if "tau" in fp:
            jm(f"r2.feh.{tag}.tau", f"feh_pymc/{k}/tau", 2)
    for lab, tag in (("lamost_330", "lam"), ("xp_330", "xps"), ("xp_all", "xpa")):
        for mode in ("base", "tau"):
            P = f"feh_boot/{lab}/{mode}/hpx4/"
            je(f"r2.fehb.{tag}.{mode}.sd", P + "beta_Ks_sd", 3)
            je(f"r2.fehb.{tag}.{mode}.lo", P + "beta_Ks_lo95", 3, sign=True)
            je(f"r2.fehb.{tag}.{mode}.hi", P + "beta_Ks_hi95", 3, sign=True)
            je(f"r2.fehb.{tag}.{mode}.pt", f"feh_boot/{lab}/{mode}/beta_Ks", 3, sign=True)
    d("d.r2.fehb.lam.tau.nsig", lambda a, s: abs(a) / s, ["r2.fehb.lam.tau.pt", "r2.fehb.lam.tau.sd"], "|a| / b", 1)
    d("d.r2.fehb.xpa.tau.nsig", lambda a, s: abs(a) / s, ["r2.fehb.xpa.tau.pt", "r2.fehb.xpa.tau.sd"], "|a| / b", 1)

    # --- W3 & W12: 5-fold spatial CV inversion ---
    je("r2.cv.nfolds", "spatial_cv/n_folds")
    for bs, btag in (("all11", "11"), ("opt_nir", "on"), ("opt_only", "opt")):
        for mod, mtag in (("base", "b"), ("tau_f0", "t")):
            P = f"spatial_cv/band_sets/{bs}/{mod}/"
            je(f"r2.cv.{btag}.{mtag}.nb", P + "n_bands_med", 0)
            je(f"r2.cv.{btag}.{mtag}.n", P + "ebv_vs_b19_dr4/n")
            je(f"r2.cv.{btag}.{mtag}.e.med", P + "ebv_vs_b19_dr4/median", 3, sign=True)
            je(f"r2.cv.{btag}.{mtag}.e.mad", P + "ebv_vs_b19_dr4/mad_sigma", 3)
            je(f"r2.cv.{btag}.{mtag}.e.dec", P + "ebv_vs_b19_dr4/deconv_mad", 3)
            je(f"r2.cv.{btag}.{mtag}.e.form", P + "ebv_vs_b19_dr4/pred_sd_med", 3)
            je(f"r2.cv.{btag}.{mtag}.e.c68", P + "ebv_vs_b19_dr4/cov68_total", 0, scale=100)
            je(f"r2.cv.{btag}.{mtag}.e.c95", P + "ebv_vs_b19_dr4/cov95_total", 0, scale=100)
            je(f"r2.cv.{btag}.{mtag}.e23.n", P + "ebv_vs_e23/n")
            je(f"r2.cv.{btag}.{mtag}.e23.med", P + "ebv_vs_e23/median", 3, sign=True)
            je(f"r2.cv.{btag}.{mtag}.e23.mad", P + "ebv_vs_e23/mad_sigma", 3)
            je(f"r2.cv.{btag}.{mtag}.mu.med", P + "mu_vs_dr4_all/median", 3, sign=True)
            je(f"r2.cv.{btag}.{mtag}.mu.mad", P + "mu_vs_dr4_all/mad_sigma", 3)
            je(f"r2.cv.{btag}.{mtag}.mu.dec", P + "mu_vs_dr4_all/deconv_mad", 3)
            je(f"r2.cv.{btag}.{mtag}.mu.dpct", P + "mu_vs_dr4_all/dist_frac_deconv_pct", 1)
            je(f"r2.cv.{btag}.{mtag}.mu.form", P + "mu_vs_dr4_all/pred_sd_med", 3)
            je(f"r2.cv.{btag}.{mtag}.mu.c68", P + "mu_vs_dr4_all/cov68_total", 0, scale=100)
            je(f"r2.cv.{btag}.{mtag}.mu.c95", P + "mu_vs_dr4_all/cov95_total", 0, scale=100)
            je(f"r2.cv.{btag}.{mtag}.sn.n", P + "mu_vs_dr4_poe50/n")
            je(f"r2.cv.{btag}.{mtag}.sn.mad", P + "mu_vs_dr4_poe50/mad_sigma", 3)
            je(f"r2.cv.{btag}.{mtag}.sn.dpct", P + "mu_vs_dr4_poe50/dist_frac_deconv_pct", 1)
            je(f"r2.cv.{btag}.{mtag}.cov.b19", P + "cov_b19_dr4/cov_mu_ebv", 4, sign=True)
            je(f"r2.cv.{btag}.{mtag}.r.b19", P + "cov_b19_dr4/pearson_r", 2, sign=True)
            je(f"r2.cv.{btag}.{mtag}.r.th", P + "cov_b19_dr4/theory_corr_med", 2, sign=True)
            je(f"r2.cv.{btag}.{mtag}.r.e23", P + "cov_e23/pearson_r", 2, sign=True)

    # --- W4 & W11: Predictive common-mode halo & low-metallicity forecast ---
    je("r2.halo.tau.f0", "predictive_halo/cv_tau_f0_mean", 3)
    je("r2.halo.tau.f15", "predictive_halo/cv_tau_f15_mean", 3)
    for mod, tag in (("base_indep", "base"), ("tau_f0", "tf0"), ("tau_f15", "tf15")):
        P = f"predictive_halo/red_optical_cv/{mod}/all/"
        je(f"r2.halo.{tag}.n", P + "n")
        je(f"r2.halo.{tag}.bias", P + "bias_pct", 1, sign=True)
        je(f"r2.halo.{tag}.dmad", P + "deconv_mad_pct", 1)
        je(f"r2.halo.{tag}.drms", P + "deconv_rms_pct", 1)
        je(f"r2.halo.{tag}.pred", P + "pred_sd_med_pct", 1)
        je(f"r2.halo.{tag}.c68", P + "cov68_total", 0, scale=100)
        je(f"r2.halo.{tag}.c95", P + "cov95_total", 0, scale=100)
        je(f"r2.halo.{tag}.sn.dmad", f"predictive_halo/red_optical_cv/{mod}/poe50/deconv_mad_pct", 1)
        je(f"r2.halo.{tag}.sn.c68", f"predictive_halo/red_optical_cv/{mod}/poe50/cov68_total", 0, scale=100)
        je(f"r2.halo.{tag}.sn.c95", f"predictive_halo/red_optical_cv/{mod}/poe50/cov95_total", 0, scale=100)
    # 50 kpc ensembles & systematics
    je("r2.s50.phot", "predictive_halo/stream_50kpc/combined_phot_noise_mag", 3)
    for nn in ("N10", "N25", "N50"):
        P = f"predictive_halo/stream_50kpc/ensembles/{nn}/"
        je(f"r2.s50.{nn}.rms", P + "mean_rms_pct", 1)
        je(f"r2.s50.{nn}.med", P + "median_mad_pct", 1)
        je(f"r2.s50.{nn}.c95", P + "cov95_mean", 0, scale=100)
    je("r2.s50.sys.blam", "predictive_halo/stream_50kpc/sys_beta_opt/lamost_ry_mean", 3, sign=True)
    je("r2.s50.sys.bxp", "predictive_halo/stream_50kpc/sys_beta_opt/xp_all_ry_mean", 3, sign=True)
    je("r2.s50.sys.bdiff", "predictive_halo/stream_50kpc/sys_beta_opt/lamost_minus_xp_all_mag_per_dex", 3, sign=True)
    je("r2.s50.sys.bpct", "predictive_halo/stream_50kpc/sys_beta_opt/lamost_minus_xp_all_pct_per_dex", 1)
    je("r2.s50.sys.filt", "predictive_halo/stream_50kpc/sys_beta_opt/filter_transform_0015mag_pct", 1)
    # Low-Z held-out subsets
    for sub, tag in (("lamost_lt_m03", "lm3"), ("lamost_lt_m05", "lm5"), ("xp_lt_m03", "xm3"), ("xp_lt_m05", "xm5")):
        P = f"predictive_halo/low_metallicity_cv/{sub}/"
        je(f"r2.lz.{tag}.n", P + "n")
        je(f"r2.lz.{tag}.zmed", P + "z_med", 2, sign=True)
        je(f"r2.lz.{tag}.noz.bias", P + "no_z_bias_pct", 1, sign=True)
        je(f"r2.lz.{tag}.noz.mad", P + "no_z_mad_pct", 1)
    je("r2.lz.lm3.lam.bias", "predictive_halo/low_metallicity_cv/lamost_lt_m03/lamost_plz/bias_pct", 1, sign=True)
    je("r2.lz.lm3.lam.mad", "predictive_halo/low_metallicity_cv/lamost_lt_m03/lamost_plz/mad_pct", 1)
    je("r2.lz.lm5.lam.bias", "predictive_halo/low_metallicity_cv/lamost_lt_m05/lamost_plz/bias_pct", 1, sign=True)
    je("r2.lz.lm5.xp.bias", "predictive_halo/low_metallicity_cv/lamost_lt_m05/xp_plz_with_xp_z/bias_pct", 1, sign=True)
    je("r2.lz.xm3.xp.bias", "predictive_halo/low_metallicity_cv/xp_lt_m03/xp_plz/bias_pct", 1, sign=True)
    je("r2.lz.xm3.xp.mad", "predictive_halo/low_metallicity_cv/xp_lt_m03/xp_plz/mad_pct", 1)
    je("r2.lz.xm5.xp.bias", "predictive_halo/low_metallicity_cv/xp_lt_m05/xp_plz/bias_pct", 1, sign=True)
    je("r2.lz.xm5.lam.bias", "predictive_halo/low_metallicity_cv/xp_lt_m05/lamost_plz_with_xp_z/bias_pct", 1, sign=True)

    # --- W12: Far-disk 10 kpc forward test ---
    je("r2.fd.n", "far_disk/n_stars")
    je("r2.fd.d", "far_disk/d_kpc", 0)
    for cname, tag in (("opt_only_fixed_RV", "of"), ("opt_only_var_RV_0p3", "ov"),
                       ("opt_nir_fixed_RV", "nf"), ("opt_nir_var_RV_0p3", "nv")):
        P = f"far_disk/cases/{cname}/"
        je(f"r2.fd.{tag}.e.mad", P + "ebv/mad_sigma", 3)
        je(f"r2.fd.{tag}.e.c68", P + "ebv/cov68_formal", 0, scale=100)
        je(f"r2.fd.{tag}.e.c95", P + "ebv/cov95_formal", 0, scale=100)
        je(f"r2.fd.{tag}.mu.mad", P + "mu/mad_sigma", 3)
        je(f"r2.fd.{tag}.mu.dpct", P + "mu/dist_frac_mad_pct", 1)
        je(f"r2.fd.{tag}.r", P + "cov/pearson_r", 2, sign=True)
        je(f"r2.fd.{tag}.rth", P + "cov/theory_corr_med", 2, sign=True)

    # --- Code constants for Review 2 ---
    from_code("c.r2.nfolds", 5, "scripts/exp5_mcmc.py", r"n_folds: int = 5")
    from_code("c.r2.poe.hi", 50, "scripts/exp5_review2.py", r'poe_dr4"\] > 50\.0')
    from_code("c.r2.rv.sd", 0.3, "scripts/exp5_review2.py", r"\(0\.3, \"var_RV_0p3\"\)", 1)
    from_code("c.r2.fd.elo", 0.8, "scripts/exp5_review2.py", r"uniform\(0\.8, 1\.4", 1)
    from_code("c.r2.fd.ehi", 1.4, "scripts/exp5_review2.py", r"uniform\(0\.8, 1\.4", 1)
    from_code("c.r2.zcut1", -0.3, "scripts/exp5_review2.py", r"lamost_lt_m03.*< -0\.3", 1, sign=True)
    from_code("c.r2.zcut2", -0.5, "scripts/exp5_review2.py", r"lamost_lt_m05.*< -0\.5", 1, sign=True)
    from_code("c.r2.nsim.dp", 25, "scripts/exp5_review2.py", r"n_sim=25", note="offset-recovery simulations per scenario")
    from_code("c.r2.filt.mag", 0.015, "scripts/exp5_review2.py", r"pct \* 0\.015", 3, note="illustrative filter transfer error (mag)")
    from_code("c.r2.pix.off", 5, "scripts/exp5_review2.py", r"normal\(0\.0, 0\.005", note="5 uas pixel-correlated parallax offset")
    from_code("c.r2.g19.g", 3.518, "scripts/exp5_mcmc.py", r'"g": 3\.518', 3)
    from_code("c.r2.g19.r", 2.617, "scripts/exp5_mcmc.py", r'"r": 2\.617', 3)
    from_code("c.r2.g19.Ks", 0.303, "scripts/exp5_mcmc.py", r'"Ks": 0\.3026', 3)
    from_code("c.r2.g19.av", 2.742, "scripts/exp5_mcmc.py", r"2\.742 \* WC19_AV", 3)
    R.add("c.wg.r0", 0.0, "0.000", "code", "scripts/model.py", "REDDENING_FREE = {'WG': 0.0}")


def define_literature() -> None:
    path = HERE / "literature_values.csv"
    if not path.exists():
        return
    for row in csv.DictReader(path.open()):
        if not row["key"] or row["key"].startswith("#"):
            continue
        if row["nd"] == "":
            raw, tex = int(row["value"]), integer(int(row["value"]))
        else:
            raw = float(row["value"])
            tex = num(raw, int(row["nd"]), bool(row["sign"]))
        R.add(row["key"], raw, tex, "literature", "paper/literature_values.csv",
              f"{row['source']}, {row['locator']}", f"{row['url']} [{row['checked']}]")


# ---------------------------------------------------------------- tables
def v(key: str) -> str:
    assert key in R.rows, f"table uses undefined key {key}"
    return f"\\val{{{key}}}"


def pm(a: str, b: str) -> str:
    return f"${v(a)}\\pm{v(b)}$"


BANDTEX = {"Ks": "$K_s$", "W1": "$W1$", "W2": "$W2$", "W3": "$W3$", "G": "$G$", "BP": "$G_{\\rm BP}$",
           "RP": "$G_{\\rm RP}$", "WG": "$W_G$", **{b: f"${b}$" for b in "grizyJH"}}


def table_sample() -> str:
    rows = [
        ("\\citet{Guo2025} Table A.1", v("n.stars")),
        ("\\quad Low-amplitude $\\delta$~Sct / HADS", f"{v('n.dsct')} / {v('n.hads')}"),
        ("\\quad Photometric measurements (" + v("n.bands") + " bands)", v("n.mags")),
        ("Gaia DR3 counterpart within " + v("c.cone") + "\\arcsec", v("dr3.n")),
        ("Gaia DR4 counterpart (\\texttt{dr3\\_neighbourhood})", v("dr4.n")),
        ("\\quad Retaining DR3 \\texttt{source\\_id}", v("dr4.nsame")),
        ("\\quad No DR4 parallax (acceleration / orbital NSS)", f"{v('dr4.nacc')} / {v('dr4.norbit')}"),
        ("With DR4 parallax", v("dr4.nplx")),
        ("With DR4 parallax and \\texttt{tentative\\_parallax\\_bias}", v("dr4.nusable")),
        ("Fit sample (also DR3 $Z_5$, match $<" + v("c.sep") + "\\arcsec$)", v("n.fit")),
        ("\\quad Photometric measurements", v("n.fit.mags")),
        ("\\quad Clean subset (RUWE $<" + v("c.ruwe") + "$ in both releases)", v("n.ruwe")),
        ("\\quad Strict astrometric quality cut (Section~\\ref{sec:excess})", v("n.cut")),
        ("\\quad With LAMOST [Fe/H]", v("n.fit.lamost")),
        ("\\quad With Gaia XP [M/H]", v("n.fit.xp")),
        ("Non-variable control sample (color-restricted)", v("ctrl.n")),
    ]
    body = " \\\\\n".join(f"{a} & {b}" for a, b in rows)
    return ("\\begin{deluxetable}{lr}\n\\tablecaption{Sample Selection and Cross-Match Summary\\label{tab:sample}}\n"
            "\\tablehead{\\colhead{Selection Step} & \\colhead{$N$}}\n\\startdata\n" + body + "\n\\enddata\n"
            "\\tablecomments{All " + v("n.ruwe") + " stars in the clean subset (RUWE $<" + v("c.ruwe") +
            "$ in both releases) also have five- or six-parameter Gaia DR4 solutions. "
            "NSS denotes non-single-star astrometric solutions.}\n"
            "\\end{deluxetable}\n")


def table_pl() -> str:
    lines = []
    for b in BANDS:
        lines.append(" & ".join([
            BANDTEX[b], v(f"lam.{b}"), v(f"R.{b}"), v(f"n.fit.{b}"),
            pm(f"pl.dr3z5.{b}.alpha", f"pl.dr3z5.{b}.alphasd"), pm(f"pl.dr3z5.{b}.M0", f"pl.dr3z5.{b}.M0sd"),
            v(f"pl.dr3z5.{b}.s"),
            pm(f"pl.dr4bias.{b}.alpha", f"pl.dr4bias.{b}.alphasd"), pm(f"pl.dr4bias.{b}.M0", f"pl.dr4bias.{b}.M0sd"),
            v(f"pl.dr4bias.{b}.s"),
            pm(f"fl.dr4.all.f15.{b}.M0", f"fl.dr4.all.f15.{b}.M0sd"), v(f"fl.dr4.all.f15.{b}.s")]))
    lines.append("\\hline")
    for b, tag in (("G", "gb.14"), ("BP", "gb.14"), ("RP", "gb.14"), ("WG", "gb.wg")):
        lam = v(f"lam.{b}") if b != "WG" else "\\nodata"
        rj = v(f"R.{b}") if b != "WG" else v("c.wg.r0")
        lines.append(" & ".join([
            BANDTEX[b], lam, rj, v(f"n.fit.{b}"), "\\nodata", "\\nodata", "\\nodata",
            pm(f"{tag}.{b}.alpha", f"{tag}.{b}.alphasd"), pm(f"{tag}.{b}.M0", f"{tag}.{b}.M0sd"), v(f"{tag}.{b}.s"),
            "\\nodata", "\\nodata"]))
    body = " \\\\\n".join(lines).replace("\\hline \\\\\n", "\\hline\n")
    return (
        "\\begin{deluxetable*}{lrrrccccccccc}\n\\tabletypesize{\\footnotesize}\n"
        "\\tablecaption{Multiband Period--Luminosity Relations $M = M_0 + \\alpha\\log_{10}(P/P_0)$ at $P_0 = " +
        v("c.P0") + "$\\,h for the " + v("n.fit") + " Fit Stars\\label{tab:pl}}\n"
        "\\tablehead{\\colhead{} & \\colhead{} & \\colhead{} & \\colhead{} & \\multicolumn{3}{c}{DR3, $Z_5$-Subtracted} & "
        "\\multicolumn{3}{c}{DR4, Bias-Subtracted} & \\multicolumn{2}{c}{DR4, $+" + v("c.floor") +
        "$\\,$\\mu$as Floor} \\\\\n"
        "\\colhead{Band} & \\colhead{$\\lambda_{\\rm eff}$} & \\colhead{$R_j$} & \\colhead{$N$} & \\colhead{$\\alpha$} & "
        "\\colhead{$M_0$} & \\colhead{$s$} & \\colhead{$\\alpha$} & \\colhead{$M_0$} & \\colhead{$s$} & "
        "\\colhead{$M_0$} & \\colhead{$s$} \\\\\n"
        "\\colhead{} & \\colhead{($\\mu$m)} & \\colhead{} & \\colhead{} & \\colhead{} & \\colhead{(mag)} & \\colhead{(mag)} & "
        "\\colhead{} & \\colhead{(mag)} & \\colhead{(mag)} & \\colhead{(mag)} & \\colhead{(mag)}}\n"
        "\\startdata\n" + body + "\n\\enddata\n"
        "\\tablecomments{Photometric systems are Pan-STARRS1 (AB) for $grizy$, 2MASS (Vega) for $JHK_s$, "
        "AllWISE (Vega) for $W1$--$W3$, and Gaia DR4 (Vega) for $G$, $G_{\\rm BP}$, $G_{\\rm RP}$, and $W_G$. "
        "Extinction ratios $R_j = A_j/E(B-V)$ are evaluated from \\citet{Cardelli1989} at $\\lambda_{\\rm eff}$ "
        "with $R_V=" + v("c.RV") + "$ (extrapolating the IR power law to $W1$--$W3$; Section~\\ref{sec:model} "
        "tests sensitivity to \\citealt{WangChen2019} mid-IR ratios), and $R_{W_G}=0$ as fitted "
        "(Section~\\ref{sec:gaia_bands}). "
        "$N$ is the number of fit stars with photometry in each band. The $G$, $G_{\\rm BP}$, and $G_{\\rm RP}$ "
        "relations come from a joint fit of the " + v("n.bands") + " baseline bands plus those three, whereas "
        "$W_G = G - " + v("c.wg") + "\\,(G_{\\rm BP}-G_{\\rm RP})$ comes from a separate fit of the " + v("n.bands") +
        " baseline bands plus $W_G$ alone. The per-band scatter parameter $s$ depends on the fitted band set and "
        "adopted parallax uncertainties (Section~\\ref{sec:excess}) and should be compared only within a column "
        "block.}\n"
        "\\end{deluxetable*}\n")


def table_zp() -> str:
    def row(label, n, pre, dplx=None, band="Ks"):
        dp = pm(f"{dplx}.dplx", f"{dplx}.dplxsd") if dplx else "\\nodata"
        return " & ".join([label, n, pm(f"{pre}.{band}.M0", f"{pre}.{band}.M0sd"),
                           pm(f"{pre}.{band}.alpha", f"{pre}.{band}.alphasd"), v(f"{pre}.{band}.s"), dp])
    fl = "\\,+\\," + v("c.floor") + "\\,$\\mu$as floor"
    rows = [
        " & ".join(["\\citet{Guo2025}, Table 2", "\\nodata", f"${v('guo.Ks.M0')}$", f"${v('guo.Ks.alpha')}$",
                    v("guo.Ks.s"), "\\nodata"]),
        row("Table A.1 distance moduli (reproduction)", v("n.stars"), "repro"),
        "\\hline",
        row("DR3, raw parallax", v("n.fit"), "pl.dr3raw"),
        row("DR3, $Z_5$-subtracted", v("n.fit"), "pl.dr3z5"),
        row("DR3, $Z_5$-subtracted, free $\\delta\\varpi$", v("n.fit"), "pl.dr3z5dplx", "pl.dr3z5dplx"),
        row("DR3, $Z_5$-subtracted" + fl, v("fl.dr3.all.f15.N"), "fl.dr3.all.f15"),
        "\\hline",
        row("DR4, raw parallax", v("n.fit"), "pl.dr4raw"),
        row("DR4, bias-subtracted", v("n.fit"), "pl.dr4bias"),
        row("DR4, bias-subtracted, free $\\delta\\varpi$", v("n.fit"), "pl.dr4biasdplx", "pl.dr4biasdplx"),
        row("DR4, bias-subtracted, clean subset (RUWE $<" + v("c.ruwe") + "$)", v("n.ruwe"), "pl.dr4bias.ruwe"),
        row("DR4, bias-subtracted" + fl, v("fl.dr4.all.f15.N"), "fl.dr4.all.f15"),
        row("DR4, bias-subtracted" + fl + ", strict quality cut", v("fl.dr4.cut.f15.N"), "fl.dr4.cut.f15"),
        row("DR4, bias-subtracted, with $G$, $G_{\\rm BP}$, and $G_{\\rm RP}$", v("n.fit"), "gb.14"),
        row("DR4, bias-subtracted, Gaia XP [M/H] term", v("feh.all.xp.N"), "feh.all.xp"),
    ]
    body = " \\\\\n".join(rows).replace("\\hline \\\\\n", "\\hline\n")
    return (
        "\\begin{deluxetable*}{lrcccc}\n\\tabletypesize{\\footnotesize}\n"
        "\\tablecaption{$K_s$-Band Period--Luminosity Zero Point, Slope, and Scatter Under Alternative Parallax "
        "Treatments\\label{tab:zp}}\n"
        "\\tablehead{\\colhead{Model Variant} & \\colhead{$N$} & \\colhead{$M_0$ (mag)} & \\colhead{$\\alpha$} & "
        "\\colhead{$s$ (mag)} & \\colhead{$\\delta\\varpi$ ($\\mu$as)}}\n\\startdata\n" + body + "\n\\enddata\n"
        "\\tablecomments{The first two rows use Gaussian distance-modulus priors; all other rows use the parallax "
        "likelihood of Equation~(\\ref{eq:plx}). The free parameter $\\delta\\varpi$ is a global residual offset "
        "added to the model parallax with prior $\\mathcal{N}(0, (" + v("c.prior.dplx") +
        "\\,\\mu{\\rm as})^2)$. In the final row, $M_0$ is evaluated at the pivot metallicity $Z_0 = " +
        v("c.feh.pivot") + "$\\,dex.}\n"
        "\\end{deluxetable*}\n")


def table_plz() -> str:
    lines = []
    for b in BANDS:
        lines.append(" & ".join([
            BANDTEX[b], pm(f"feh.same.lamost.{b}.beta", f"feh.same.lamost.{b}.betasd"),
            pm(f"feh.same.xp.{b}.beta", f"feh.same.xp.{b}.betasd"),
            pm(f"feh.all.xp.{b}.beta", f"feh.all.xp.{b}.betasd"),
            v(f"feh.same.none.{b}.s"), v(f"feh.same.lamost.{b}.s"), v(f"feh.all.none.{b}.s"), v(f"feh.all.xp.{b}.s")]))
    body = " \\\\\n".join(lines)
    return (
        "\\begin{deluxetable*}{lccccccc}\n\\tabletypesize{\\footnotesize}\n"
        "\\tablecaption{Metallicity Coefficients $\\beta$ of the Multiband Period--Luminosity--Metallicity "
        "Relation with Gaia DR4 Parallaxes\\label{tab:plz}}\n"
        "\\tablehead{\\colhead{} & \\multicolumn{3}{c}{$\\beta$ (mag\\,dex$^{-1}$)} & \\multicolumn{4}{c}{$s$ (mag)} \\\\\n"
        "\\colhead{Band} & \\colhead{LAMOST} & \\colhead{XP, Same Stars} & \\colhead{XP, All} & "
        "\\colhead{No Term} & \\colhead{LAMOST} & \\colhead{No Term} & \\colhead{XP, All} \\\\\n"
        "\\colhead{} & \\colhead{($N=" + v("feh.same.lamost.N") + "$)} & \\colhead{($N=" + v("feh.same.xp.N") +
        "$)} & \\colhead{($N=" + v("feh.all.xp.N") + "$)} & \\colhead{($N=" + v("feh.same.none.N") + "$)} & "
        "\\colhead{($N=" + v("feh.same.lamost.N") + "$)} & \\colhead{($N=" + v("feh.all.none.N") + "$)} & "
        "\\colhead{($N=" + v("feh.all.xp.N") + "$)}}\n"
        "\\startdata\n" + body + "\n\\enddata\n"
        "\\tablecomments{The metallicity term added to Equation~(\\ref{eq:pl}) is $\\beta_j\\,(Z_i - Z_0)$ with "
        "pivot $Z_0 = " + v("c.feh.pivot") + "$\\,dex, where $Z_i$ is LAMOST [Fe/H] or Gaia XP [M/H]. "
        "Metallicities are treated as exact in the baseline independent-band fit, so the quoted uncertainties "
        "and significances are conditional on the adopted abundances and error model; Section~\\ref{sec:feh} "
        "reports refits under a " + v("c.floor") + "\\,$\\mu$as floor, common-mode dispersion, errors-in-variables "
        "propagation, and spatial-block resampling.}\n"
        "\\end{deluxetable*}\n")


def table_lit() -> str:
    def ours(band, pre, n):
        return " & ".join([BANDTEX[band], "This work", "DR4, bias-subtracted", n,
                           pm(f"{pre}.alpha", f"{pre}.alphasd"), pm(f"{pre}.M0", f"{pre}.M0sd")])

    def lit(cite, plx, ref, band):
        nkey = f"lit.{ref}.{band}.n"
        nval = v(nkey) if nkey in R.rows else "\\nodata"
        return " & ".join(["", cite, plx, nval, pm(f"lit.{ref}.{band}.alpha", f"lit.{ref}.{band}.alphasd"),
                           f"${v(f'd.lit.{ref}.{band}.M')}\\pm{v(f'lit.{ref}.{band}.zpsd')}$"])
    rows = [
        ours("Ks", "pl.dr4bias.Ks", v("n.fit")),
        " & ".join(["", "\\citet{Guo2025}", "DR3", v("lit.guo.n"), pm("guo.Ks.alpha", "lit.guo.Ks.alphasd"),
                    pm("guo.Ks.M0", "lit.guo.Ks.M0sd")]),
        lit("\\citet{Jayasinghe2020}", "DR2", "jay", "Ks"),
        lit("\\citet{Liu2025}", "DR3", "liu", "Ks"),
        lit("\\citet{Jia2025}", "DR3", "jia", "Ks"),
        "\\hline",
        ours("G", "gb.14.G", v("n.fit")),
        lit("\\citet{Jayasinghe2020}", "DR2", "jay", "G"),
        lit("\\citet{Liu2025}", "DR3", "liu", "G"),
        lit("\\citet{Jia2025}", "DR3", "jia", "G"),
        lit("\\citet{Hey2026}", "DR3", "hey", "G"),
        lit("\\citet{GaiaCollaboration2026Clementini}, HADS", "DR4", "gdr4", "G"),
        "\\hline",
        ours("WG", "gb.wg.WG", v("n.fit")),
        lit("\\citet{Liu2025}", "DR3", "liu", "WG"),
        lit("\\citet{Jia2025}", "DR3", "jia", "WG"),
    ]
    body = " \\\\\n".join(rows).replace("\\hline \\\\\n", "\\hline\n")
    return (
        "\\begin{deluxetable*}{lllrcc}\n\\tabletypesize{\\footnotesize}\n"
        "\\tablecaption{Comparison with Published $\\delta$ Sct Period--Luminosity Relations Evaluated at $P_0 = " +
        v("c.P0") + "$\\,h\\label{tab:lit}}\n"
        "\\tablehead{\\colhead{Band} & \\colhead{Reference} & \\colhead{Gaia Release} & \\colhead{$N$} & "
        "\\colhead{$\\alpha$} & \\colhead{$M(P_0)$ (mag)}}\n\\startdata\n" + body + "\n\\enddata\n"
        "\\tablecomments{Published zero points are shifted to $P_0$ ($\\log_{10}(P_0/{\\rm d}) = " + v("d.logP0.days") +
        "$) using each study's own slope; quoted uncertainties are the published zero-point uncertainties. "
        "\\citet{Liu2025} and \\citet{Jia2025} define the Wesenheit index with a color coefficient of " +
        v("lit.wes.coeff") + ", compared with " + v("c.wg") + " here. For \\citet{Hey2026}, the larger of the "
        "asymmetric uncertainties is listed. Samples, pulsation-mode selection, extinction treatment, and parallax "
        "zero-point handling differ across studies.}\n"
        "\\end{deluxetable*}\n")


# ---------------------------------------------------------------- output
def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def commit_of(rel_to_p2: str) -> str:
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(P2 / rel_to_p2)], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(P2 / rel_to_p2)], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout.strip()
        return (out or "uncommitted") + ("+modified" if out and dirty else "")
    except Exception:
        return "unknown"


def render() -> dict[str, str]:
    define_sample(); define_fits(); define_code(); define_literature(); define_derived(); define_dust(); define_review(); define_runtime(); define_review2()  # noqa: E702
    files: dict[str, str] = {}
    head = ("% Generated by paper/build_macros.py. Do not edit: change the source file or the script and rebuild.\n"
            "% Each value: \\defval{key}{printed value}  % kind | source | selector | unrounded\n"
            "\\makeatletter\n"
            "\\providecommand{\\defval}[2]{\\@namedef{v@#1}{#2}}\n"
            "\\providecommand{\\val}[1]{\\@ifundefined{v@#1}{\\PackageError{p2macros}{Undefined value key '#1'}{Run "
            "paper/build_macros.py}\\textbf{??}}{\\ensuremath{\\@nameuse{v@#1}}}}\n"
            "\\makeatother\n")
    lines = [head]
    for key, r in R.rows.items():
        raw = f"{r['raw']:.10g}" if isinstance(r["raw"], float) else str(r["raw"])
        lines.append(f"\\defval{{{key}}}{{{r['tex']}}}  % {r['kind']} | {r['source']} | {r['selector']} | {raw}")
    files["macros.tex"] = "\n".join(lines) + "\n"
    # provenance
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["key", "printed", "unrounded", "kind", "source", "selector", "written_by", "source_sha256",
                "source_commit", "note"])
    for key, r in R.rows.items():
        src = r["source"]
        p = P2 / src
        isfile = src != "macros" and p.exists()
        raw = f"{r['raw']:.10g}" if isinstance(r["raw"], float) else str(r["raw"])
        w.writerow([key, r["tex"].replace("{,}", ","), raw, r["kind"], src, r["selector"], r["script"],
                    sha(p) if isfile else "", commit_of(src) if isfile else "", r["note"]])
    files["provenance.csv"] = buf.getvalue()
    files["tab_sample.tex"] = table_sample()
    files["tab_pl.tex"] = table_pl()
    files["tab_zp.tex"] = table_zp()
    files["tab_plz.tex"] = table_plz()
    files["tab_lit.tex"] = table_lit()
    return files


def main() -> int:
    files = render()
    check = "--check" in sys.argv
    bad = []
    for name, text in files.items():
        p = HERE / name
        if check:
            # the commit column changes when files are committed; compare everything else
            def strip(t, name=name):
                if name != "provenance.csv":
                    return t
                rows = list(csv.reader(t.splitlines()))
                drop = rows[0].index("source_commit")
                return [r[:drop] + r[drop + 1:] for r in rows]
            if not p.exists() or strip(p.read_text()) != strip(text):
                bad.append(name)
        else:
            p.write_text(text)
    kinds = pd.Series([r["kind"] for r in R.rows.values()]).value_counts().to_dict()
    print(f"{len(R.rows)} keys {kinds}")
    if check:
        print("stale: " + ", ".join(bad) if bad else "macros, provenance and tables are up to date")
        return 1 if bad else 0
    print("wrote", ", ".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
