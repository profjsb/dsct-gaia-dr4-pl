"""Per-star sample statistics for the P2 paper -> results/paper_sample_stats.json.

    uv run python p2_dsct_pl_relations/paper/sample_stats.py

Reads only files already on disk (no network):
  data_inputs/guo2025_tablea1.csv        Guo+2025 Table A.1 (scripts/fetch_inputs.py)
  results/dr3_match_tablea1.parquet      DR3 positional match (scripts/match_dr3.py)
  results/dr4_sample.parquet             DR4 columns via dr3_neighbourhood (scripts/fetch_dr4.py, queries 01-04)
The sample is assembled by scripts/exp_common.build_full (the same function every fit script uses), so the
counts here are the counts the fits saw. Every number is written with the SHA-256 of its inputs.
paper/build_macros.py turns this JSON into TeX macros.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))

from exp_common import build_full  # noqa: E402
from model import LAMBDA_EFF, ext_coeff  # noqa: E402
from p2common import INPUTS, RESULTS  # noqa: E402

G_BINS = [0, 12, 13, 14, 15, 22]          # same bins as scripts/exp1_pulls.py
G_LABELS = ["lt12", "12to13", "13to14", "14to15", "gt15"]
QUALITY_RUWE = 1.4                        # fit_parallax.py "[RUWE<1.4]" cases
OUT = RESULTS / "paper_sample_stats.json"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def q(x, p) -> float:
    return float(np.nanpercentile(np.asarray(x, float), p))


def mu_from_plx(plx_mas):
    return 10.0 - 5.0 * np.log10(plx_mas)


def main() -> None:
    d, s, both = build_full()
    # align the two match tables to the star table by name (two stars share a sort key, so row order differs)
    m4 = pd.read_parquet(RESULTS / "dr4_sample.parquet").set_index("name").loc[s.name].reset_index()
    m3 = pd.read_parquet(RESULTS / "dr3_match_tablea1.parquet").set_index("name").loc[s.name].reset_index()
    assert list(m4.name) == list(s.name) and list(m3.name) == list(s.name)
    out: dict = {"inputs": {str(p.relative_to(ROOT)): sha(p) for p in (
        INPUTS / "guo2025_tablea1.csv", RESULTS / "dr3_match_tablea1.parquet", RESULTS / "dr4_sample.parquet")}}

    # ---- Table A.1 as deposited
    ta = {"n_stars": len(s), "n_dsct": int((s.type == "DSCT").sum()), "n_hads": int((s.type == "HADS").sum()),
          "n_mags": len(d.obs), "n_feh_lamost": int(s.feh.notna().sum()), "n_bands": len(d.bands),
          "period_h_min": float(s.period_h.min()), "period_h_median": float(s.period_h.median()),
          "period_h_max": float(s.period_h.max()),
          "min_bands_per_star": int(d.obs.groupby("star").size().min()),
          "n_mags_by_band": {b: int((d.obs.band == b).sum()) for b in d.bands}}
    # what parallax the deposited distance moduli correspond to
    ok3 = s.plx3.notna() & (s.plx3 > 0) & s.z5.notna()
    ta["mod_minus_mu_raw_dr3_median"] = float((s.mu - mu_from_plx(s.plx3))[ok3].median())
    ta["mod_minus_mu_z5_dr3_median"] = float((s.mu - mu_from_plx(s.plx3 - s.z5))[ok3].median())
    ta["mod_minus_mu_z5_dr3_robust_sd"] = float(1.4826 * (s.mu - mu_from_plx(s.plx3 - s.z5))[ok3].sub(
        (s.mu - mu_from_plx(s.plx3 - s.z5))[ok3].median()).abs().median())
    ta["plx_over_err_dr3_min_from_emod"] = float((5 / np.log(10) / s.mu_err).min())
    out["tablea1"] = ta

    # ---- DR3 positional match
    out["dr3_match"] = {
        "n_matched": int(m3.dr3_source_id.notna().sum()),
        "sep_arcsec_median": float(m3.sep_arcsec.median()), "sep_arcsec_min": float(m3.sep_arcsec.min()),
        "sep_arcsec_max": float(m3.sep_arcsec.max()), "n_multi_candidate": int((m3.n_cand > 1).sum()),
        "z5_median_mas": float(s.z5.median()), "z5_min_mas": float(s.z5.min()), "z5_max_mas": float(s.z5.max()),
        "n_with_z5": int(s.z5.notna().sum()),
    }

    # ---- DR3 -> DR4
    has4 = s.plx4.notna()
    nop = m4[~has4.to_numpy()]
    dr4 = {
        "n_matched": int(m4.source_id.notna().sum()),
        "n_probable_match": int(m4.probable_match.fillna(False).astype(bool).sum()),
        "n_same_id": int((m4.source_id == m4.dr3_source_id).sum()),
        "n_changed_id": int((m4.source_id != m4.dr3_source_id).sum()),
        "frac_same_id_pct": float(100 * (m4.source_id == m4.dr3_source_id).mean()),
        "n_multi_candidate": int((m4.n_candidates > 1).sum()),
        "n_no_parallax": int((~has4).sum()),
        "frac_no_parallax_pct": float(100 * (~has4).mean()),
        "no_parallax_origin": {str(k): int(v) for k, v in nop.astrometry_origin.value_counts().items()},
        "n_with_parallax": int(has4.sum()),
        "n_parallax_no_bias": int((has4 & s.bias4.isna()).sum()),
        "n_usable": int((has4 & s.bias4.notna()).sum()),
        "n_both": int(both.sum()),
        "n_both_hads": int((both & (s.type == "HADS").to_numpy()).sum()),
        "n_both_dsct": int((both & (s.type == "DSCT").to_numpy()).sum()),
        "n_ruwe_ok": int((both & (s.ruwe4 < QUALITY_RUWE).to_numpy() & (s.ruwe3 < QUALITY_RUWE).to_numpy()).sum()),
        "astrometric_params": {str(int(k)): int(v) for k, v in m4.astrometric_params.value_counts().items()},
        "dG_median": float((m4.phot_g_mean_mag - m3.phot_g_mean_mag).median()),
        "dG_max_abs": float((m4.phot_g_mean_mag - m3.phot_g_mean_mag).abs().max()),
    }
    # mirrors exp1c_cut_refit.py's quality cut (asserted against the committed N there by build_macros.py)
    inb = d.obs.star.isin(np.flatnonzero(both))
    dr4["n_mags_both"] = int(inb.sum())
    dr4["n_mags_both_by_band"] = {b: int((inb & (d.obs.band == b)).sum()) for b in d.bands}
    dr4["n_mags_both_by_band"].update({k: int((both & s[c].notna().to_numpy()).sum())
                                       for k, c in (("G", "g_mag"), ("BP", "bp_mag"), ("RP", "rp_mag"))})
    dr4["n_mags_both_by_band"]["WG"] = int((both & s[["g_mag", "bp_mag", "rp_mag"]].notna().all(axis=1).to_numpy()).sum())
    # exp1c_cut_refit.py's quality cut and exp1_pulls.py's "clean" cut, recomputed (checked against the CSVs' N)
    dr4["n_quality_cut"] = int((both & ((s.ruwe4 < 1.1) & (s.ruwe3 < 1.1) & s.astrometric_params.isin([31, 95])
                                        & (s.astrometric_excess_noise < 0.05)).to_numpy()).sum())
    dr4["n_clean"] = int((both & ((s.ruwe4 < 1.4) & (s.ruwe3 < 1.4) & s.astrometric_params.isin([31, 95])).to_numpy()).sum())
    dr4["n_ruwe4_gt14"] = int((both & (s.ruwe4 > 1.4).to_numpy()).sum())
    out["dr4_match"] = dr4

    # ---- parallax errors, biases, differences (stars with both corrected parallaxes unless stated)
    b = s[both]
    r = (s.e4 / s.e3)[has4 & s.e3.notna()]
    gcut = pd.cut(s.g_mag, G_BINS, labels=G_LABELS)
    plx = {
        "n_err_ratio": int(r.notna().sum()),
        "err_ratio_median": float(r.median()), "err_ratio_p16": q(r, 16), "err_ratio_p84": q(r, 84),
        "err_ratio_by_G": {lab: {"n": int(((gcut == lab) & r.notna().reindex(s.index, fill_value=False)).sum()),
                                 "median": float(r[(gcut == lab).reindex(r.index)].median())} for lab in G_LABELS},
        "e3_median_uas": float(1e3 * b.e3.median()), "e4_median_uas": float(1e3 * b.e4.median()),
        "bias4_n": int(s.bias4.notna().sum()),
        "bias4_median_uas": float(1e3 * s.bias4.median()), "bias4_p16_uas": 1e3 * q(s.bias4, 16),
        "bias4_p84_uas": 1e3 * q(s.bias4, 84), "bias4_min_uas": float(1e3 * s.bias4.min()),
        "bias4_max_uas": float(1e3 * s.bias4.max()),
        "bias4_median_by_G_uas": {lab: float(1e3 * s.bias4[gcut == lab].median()) for lab in G_LABELS},
        "z5_median_both_uas": float(1e3 * b.z5.median()),
        "raw_diff_median_uas": float(1e3 * (b.plx4 - b.plx3).median()),
        "corr_diff_median_uas": float(1e3 * b["diff"].median()),
        "plx4_corr_median_mas": float(b.p4c.median()),
        "plx4_over_err_median": float((b.p4c / b.e4).median()),
        "plx3_over_err_median": float((b.p3c / b.e3).median()),
        "G_median": float(b.g_mag.median()), "G_p05": q(b.g_mag, 5), "G_p95": q(b.g_mag, 95),
        "teff_median": float(b.teff.median()),
    }
    # distance-modulus shift a bias of the median size makes at the median parallax
    plx["dmu_from_median_bias_mag"] = float(abs(mu_from_plx(plx["plx4_corr_median_mas"])
                                                 - mu_from_plx(plx["plx4_corr_median_mas"]
                                                               + plx["bias4_median_uas"] / 1e3)))
    out["parallax"] = plx

    # ---- metallicities in the fit sample
    lam = both & s.feh.notna().to_numpy()
    out["metallicity"] = {
        "n_lamost_in_fit": int(lam.sum()),
        "n_xp_in_fit": int((both & s.mh_gspphot.notna().to_numpy()).sum()),
        "n_rvs_in_fit": int((both & s.mh_gspspec_calib.notna().to_numpy()).sum()),
        "n_lamost_and_xp": int((lam & s.mh_gspphot.notna().to_numpy()).sum()),
        "lamost_feh_robust_sd": float(1.4826 * (s.feh[lam] - s.feh[lam].median()).abs().median()),
        "lamost_feh_median": float(s.feh[lam].median()),
        "xp_mh_median_all": float(s.mh_gspphot[both].median()),
    }

    # ---- control sample (scripts/exp1_pulls.py; needs results/control_dr4_vs_dr3.parquet from fetch_control.py)
    cpath = RESULTS / "control_dr4_vs_dr3.parquet"
    if cpath.exists():
        from exp1_pulls import load_control
        c = load_control()
        lo, hi = s.bp_rp[both].quantile(0.02), s.bp_rp[both].quantile(0.98)
        cm = c[c.bp_rp.between(lo, hi)]
        out["inputs"][str(cpath.relative_to(ROOT))] = sha(cpath)
        out["control"] = {"n_rows_fetched": int(len(pd.read_parquet(cpath, columns=["source_id"]))),
                          "n_usable": int(len(c)), "n_colour_matched": int(len(cm)),
                          "bp_rp_lo": float(lo), "bp_rp_hi": float(hi),
                          "G_median": float(cm.g_mag.median())}

    # ---- extinction coefficients used (CCM89 at lambda_eff, R_V = 3.1) and E(B-V)
    bands = list(d.bands) + ["G", "BP", "RP"]
    out["extinction"] = {"rv": 3.1, "A_over_EBV": dict(zip(bands, (float(x) for x in ext_coeff(bands, 3.1)))),
                         "lambda_eff_um": {k: float(LAMBDA_EFF[k]) for k in bands},
                         "ebv_median": float(b.ebv.median()), "ebv_p95": q(b.ebv, 95)}

    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("wrote", OUT.relative_to(ROOT))
    for k in ("dr4_match", "control"):
        print(k, json.dumps(out[k], sort_keys=True)[:1500])


if __name__ == "__main__":
    main()
