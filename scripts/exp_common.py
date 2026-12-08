"""Sample assembly shared by the 2026-12-03 experiment scripts (reads cached Parquet only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fit_parallax import build_sample
from p2common import RESULTS

DR4_EXTRA = ["phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp", "astrometric_params",
             "visibility_periods_used", "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude",
             "astrometric_excess_noise", "phot_variable_flag", "amplitude_estimate", "ecl_lat", "teff",
             "mh", "mh_gspphot", "feh_gspphot", "mh_gspspec_calib", "ap_origin", "phot_g_mean_flux_over_error"]


def build_full():
    """(PLData, stars) for the Table A.1 sample with DR3 + DR4 columns, plus the good-sample mask.

    Returns d, s, both where ``both`` selects the 1,155 stars with DR3 (Z5) and DR4 (bias) parallaxes.
    s gains: diff = (plx4 - bias4) - (plx3 - z5) [mas], p3c, p4c, g_mag, bp_mag, rp_mag, G3 and DR4_EXTRA columns.
    """
    d, s = build_sample()
    m4 = pd.read_parquet(RESULTS / "dr4_sample.parquet")
    m3 = pd.read_parquet(RESULTS / "dr3_match_tablea1.parquet")
    s = s.merge(m4[["name"] + DR4_EXTRA], on="name", how="left")
    s = s.merge(m3[["name", "phot_g_mean_mag"]].rename(columns={"phot_g_mean_mag": "G3"}), on="name", how="left")
    s = s.rename(columns={"phot_g_mean_mag": "g_mag", "phot_bp_mean_mag": "bp_mag", "phot_rp_mean_mag": "rp_mag"})
    s["p3c"] = s.plx3 - s.z5
    s["p4c"] = s.plx4 - s.bias4
    s["diff"] = s.p4c - s.p3c
    both = (s.plx3.notna() & s.z5.notna() & (s.sep_arcsec < 1.5) & s.plx4.notna() & s.bias4.notna()).to_numpy()
    return d, s, both
