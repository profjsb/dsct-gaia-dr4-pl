"""Experiment 1: where does the DR4 - DR3 parallax excess come from? delta Sct sample vs a control of
    stars Gaia flags NON_VARIABLE.

    uv run python p2_dsct_pl_relations/scripts/exp1_pulls.py
Needs results/control_dr4_vs_dr3.parquet: run scripts/fetch_control.py once (queries/05). Writes results/exp1_*.csv.
Nested pulls and excesses use only rows with sigma3 > sigma4 (column N_nested); see p2exp.nested_ok.
Differences are (plx4 - bias4) - (plx3 - Z5), mas; excess is in microarcsec.
"""
import numpy as np
import pandas as pd

from exp_common import build_full
from fit_parallax import dr3_zeropoint
from p2common import RESULTS
from p2exp import excess_sd, pull_table, robust_sd


def load_control() -> pd.DataFrame:
    path = RESULTS / "control_dr4_vs_dr3.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run p2_dsct_pl_relations/scripts/fetch_control.py (queries/05) first")
    c = pd.read_parquet(path)
    c = c.rename(columns={"parallax": "plx4", "parallax_error": "e4", "tentative_parallax_bias": "bias4",
                          "ruwe": "ruwe4", "phot_g_mean_mag": "g_mag"})
    z = dr3_zeropoint(pd.DataFrame({"phot_g_mean_mag": c.g3, "nu_eff_used_in_astrometry": c.nu3,
                                    "pseudocolour": c.pc3, "ecl_lat": c.elat3, "astrometric_params_solved": c.ap3}))
    c["z5"] = np.asarray(z)
    c = c[c.plx3.notna() & c.z5.notna() & c.bias4.notna() & c.plx4.notna()]
    c = best_counterpart(c)
    c["diff"] = (c.plx4 - c.bias4) - (c.plx3 - c.z5)
    return c


def best_counterpart(c: pd.DataFrame) -> pd.DataFrame:
    """One row per DR4 source_id: the DR3 counterpart nearest on the sky, then closest in G, then lowest
    dr3_source_id. Call after dropping rows without usable DR3 parallax/zero-point so a usable match wins."""
    c = c.assign(_dg=(c.g_mag - c.g3).abs())
    c = c.sort_values(["source_id", "angular_distance", "_dg", "dr3_source_id"], na_position="last", kind="mergesort")
    return c.drop_duplicates("source_id").drop(columns="_dg").copy()


def us(df):
    """Convert to microarcsec for the pull tables."""
    return df.assign(diff=df["diff"] * 1e3, e3=df.e3 * 1e3, e4=df.e4 * 1e3)


if __name__ == "__main__":
    d, s, both = build_full()
    s = s[both].copy()
    c = load_control()
    print("dSct", len(s), "control", len(c))
    gb = [0, 12, 13, 14, 15, 22]
    clean = lambda x: x[(x.ruwe4 < 1.4) & (x.ruwe3 < 1.4) & x.astrometric_params.isin([31, 95])] if "ruwe3" in x else x
    c["bp_rp"] = c.bp_rp
    c["ruwe3"] = c.ruwe3
    c["astrometric_params"] = c.astrometric_params
    col_lo, col_hi = s.bp_rp.quantile(0.02), s.bp_rp.quantile(0.98)
    cm = c[c.bp_rp.between(col_lo, col_hi)]
    print("colour window", round(col_lo, 2), round(col_hi, 2), "control matched", len(cm))
    rows = []
    for lab, df in (("dSct all", s), ("dSct clean", clean(s)), ("control all", cm), ("control clean", clean(cm))):
        t = pull_table(us(df), "g_mag", gb).assign(sample=lab)
        tt = pull_table(us(df), "g_mag", [0, 22]).assign(sample=lab)
        rows += [t, tt]
        print(lab); print(t.round(2).to_string(index=False), "\n", tt.round(2).to_string(index=False))
    pd.concat(rows).to_csv(RESULTS / "exp1_pull_by_G.csv", index=False)
    # dSct pulls vs many properties (clean-ish: all stars; plus RUWE-clean)
    s["ruwe4"] = s.ruwe4
    specs = [("ruwe4", [0, 1.0, 1.1, 1.2, 1.4, 2, 100]), ("ruwe3", [0, 1.0, 1.1, 1.2, 1.4, 2, 100]),
             ("bp_rp", [0, 0.6, 0.8, 1.0, 1.2, 3]), ("visibility_periods_used", [0, 25, 30, 40, 100]),
             ("ipd_frac_multi_peak", [-1, 0, 5, 100]), ("ipd_gof_harmonic_amplitude", [-1, 0.1, 0.2, 0.5, 10]),
             ("astrometric_excess_noise", [-1, 0.0001, 0.05, 0.2, 10]), ("ecl_lat", [-90, 0, 30, 60, 90]),
             ("amplitude_estimate", [-1, 0.05, 0.1, 5]), ("period_h", [0, 1.5, 2.5, 5]),
             ("astrometric_params", [0, 50, 100, 3000]), ("parallax_class", None)]
    out = []
    ss = us(s)
    ss["parallax_class"] = ss.p4c
    specs[-1] = ("parallax_class", [0, 0.4, 0.55, 0.8, 5])
    for col, b in specs:
        t = pull_table(ss, col, b).assign(variable=col)
        out.append(t)
        print(col); print(t.round(2).to_string(index=False))
    # categorical: Gaia's phot_variable_flag (one row per flag value; bin = the flag)
    for flag, g in ss.groupby(ss.phot_variable_flag.fillna("NA")):
        t = pull_table(g.assign(_one=0.0), "_one", [-1, 1]).assign(bin=flag, variable="phot_variable_flag")
        out.append(t)
        print("phot_variable_flag", flag); print(t.round(2).to_string(index=False))
    pd.concat(out).to_csv(RESULTS / "exp1_pull_vs_property.csv", index=False)
    # same cut for control on the properties that exist there
    out = []
    cc = us(cm)
    for col, b in [("ruwe4", specs[0][1]), ("visibility_periods_used", specs[3][1]), ("ipd_frac_multi_peak", specs[4][1]),
                   ("astrometric_excess_noise", specs[6][1]), ("ecl_lat", specs[7][1])]:
        out.append(pull_table(cc, col, b).assign(variable=col))
    pd.concat(out).to_csv(RESULTS / "exp1_control_vs_property.csv", index=False)
    print(pd.concat(out).round(2).to_string(index=False))
