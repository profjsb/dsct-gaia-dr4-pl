"""Compare the E(B-V) the fits use (Guo+2025 Table A.1, Bayestar19 at the DR3 distance) with other
estimates at each star's sky position and DR4 distance.

    uv run python scripts/dust_compare.py fetch   # local Bayestar19 + SFD maps (see MAPS) -> results/dust_compare.csv
    uv run python scripts/dust_compare.py plot    # results/dust_compare.png, dust_compare_vs_distance.png (+ summary JSON)

Columns written (all E(B-V)-like, mag; `b19_*` are in native Bayestar19 units, see B19_TO_EBV):
    ebv_a1, ebv_a1_err        Table A.1
    b19_dr3_{p16,p50,p84}     Bayestar19 re-queried at the Table A.1 distance modulus (reproduction check)
    b19_dr4_{p16,p50,p84}     Bayestar19 at the bias-corrected DR4 distance
    b19_{dr3,dr4}_sd, _reliable   sample std; converged & reliable_dist flags
    b19_dr4_{lo,hi}           Bayestar19 median at the DR4 distance -/+ 1 sigma (distance-error term)
    sfd                       Schlegel+1998 2D map (total column, an upper bound for a 3D value)
    ebv_gsp                   Gaia DR4 GSP-Phot E(BP-RP) / EBPRP_PER_EBV (star-by-star, independent of maps)
    ebv_e23                   Edenhofer+2023 integrated extinction, posterior mean (only if the map is on
                              disk; d < 1.25 kpc)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from p2common import INPUTS, RESULTS, norm_name

OUT = RESULTS / "dust_compare.csv"
# Green+2019 Sect. 2.1 normalizes Bayestar19 via E(g-r)=0.901 E to match SFD; Bayestar19 usage docs give E(B-V)=0.884 E.
B19_TO_EBV = 0.884
# E(BP-RP)/E(B-V) for an A/F star at low extinction (Casagrande & VandenBerg 2018: R_BP - R_RP = 3.374 - 2.035).
EBPRP_PER_EBV = 1.339
# Edenhofer+2024 Sect. 7: A_V = 2.8 x (ZGR23 map value), so E(B-V) = 2.8 E / 3.1.
E23_TO_EBV = 2.8 / 3.1
E23_MAX_PC = 1250.0
# Local map files (the Argonaut web API was unreachable on 2026-12-05). From Harvard Dataverse:
#   bayestar/bayestar2019.h5 (doi:10.7910/DVN/2EJ9TX), sfd/SFD_dust_4096_{ngp,sgp}.fits (doi:10.7910/DVN/EWCNL5)
MAPS = Path(os.environ.get("DUSTMAPS_DIR", Path.home() / ".cache/dustmaps"))
E23_FILE = MAPS / "edenhofer2023" / "mean_and_std_healpix.fits"
PCT = [16.0, 50.0, 84.0]
NBIN = 8                # equal-count distance bins in distance_trend and the distance figures
PL_CASE = "DR4 bias"   # row set of results/m0_parallax_fits.csv used by infer_pl


def dist_pc(plx_mas):
    """Naive inverse-parallax distance in pc (the sample has parallax/error >= 10)."""
    return 1000.0 / np.asarray(plx_mas, float)


def mu_to_pc(mu):
    return 10.0 ** (np.asarray(mu, float) / 5.0 + 1.0)


def build_targets(tablea1: pd.DataFrame, dr4: pd.DataFrame) -> pd.DataFrame:
    """One row per Table A.1 star with a DR4 match: position, DR3 and DR4 distances, catalogue E(B-V)."""
    a = pd.DataFrame({"name": tablea1["Name"].map(norm_name), "ebv_a1": tablea1["E(B-V)"],
                      "ebv_a1_err": tablea1["e_E(B-V)"], "d_dr3": mu_to_pc(tablea1["MOD"])})
    g = dr4[["name", "l", "b", "parallax", "parallax_error", "tentative_parallax_bias", "ebpminrp"]].copy()
    g["name"] = g["name"].map(norm_name)
    plx = g.parallax - g.tentative_parallax_bias
    g["d_dr4"] = dist_pc(plx)
    g["d_dr4_lo"] = dist_pc(plx + g.parallax_error)
    g["d_dr4_hi"] = dist_pc(plx - g.parallax_error)
    g["poe_dr4"] = plx / g.parallax_error
    g["ebv_gsp"] = g.ebpminrp / EBPRP_PER_EBV
    t = a.merge(g.drop(columns=["parallax", "parallax_error", "tentative_parallax_bias", "ebpminrp"]),
                on="name", how="inner")
    return t[np.isfinite(t.d_dr4) & (t.d_dr4 > 0)].reset_index(drop=True)


def infer_pl(tablea1: pd.DataFrame, coef: pd.DataFrame, rv: float = 3.1, min_bands: int = 4,
             min_lever: float = 1.0) -> pd.DataFrame:
    """Photometric distance modulus and E(B-V) per star from the fitted P-L relations alone.

    For each star, m_j - M0_j - alpha_j log10(P/P0) = mu + R_j E(B-V) + eps_j with eps_j ~ N(0, e_j^2 + s_j^2)
    is a two-parameter weighted linear fit over its bands; no parallax and no dust map enter (the map only
    entered through the calibration of M0_j and alpha_j). ``coef`` has band, M0, alpha, sigma_int.
    Stars need ``min_bands`` bands spanning at least ``min_lever`` in R_j = A_j / E(B-V).
    Returns name, mu_pl, mu_pl_err, ebv_pl, ebv_pl_err, n_pl (formal errors; s_j is treated as independent
    between bands, which overstates the E(B-V) error if part of it is common to all bands).
    """
    from model import P0_HOURS, ext_coeff

    c = coef.set_index("band")
    bands = [b for b in c.index if f"{b}mag" in tablea1]
    R = ext_coeff(bands, rv)
    logp = np.log10(tablea1["Per"].to_numpy(float) / P0_HOURS)
    m = tablea1[[f"{b}mag" for b in bands]].to_numpy(float)
    e = tablea1[[f"e_{b}mag" for b in bands]].to_numpy(float)
    y = m - c.loc[bands, "M0"].to_numpy() - np.outer(logp, c.loc[bands, "alpha"].to_numpy())
    ok = np.isfinite(y) & np.isfinite(e)
    w = np.where(ok, 1.0 / (np.where(ok, e, 0.0) ** 2 + c.loc[bands, "sigma_int"].to_numpy() ** 2), 0.0)
    y = np.where(ok, y, 0.0)
    s0, s1, s2 = w.sum(1), (w * R).sum(1), (w * R * R).sum(1)
    t0, t1 = (w * y).sum(1), (w * R * y).sum(1)
    lever = np.where(ok, R, -np.inf).max(1) - np.where(ok, R, np.inf).min(1)
    good = (ok.sum(1) >= min_bands) & (lever >= min_lever)
    with np.errstate(invalid="ignore", divide="ignore"):
        det = s0 * s2 - s1 * s1
        out = pd.DataFrame({"name": tablea1["Name"].map(norm_name), "mu_pl": (s2 * t0 - s1 * t1) / det,
                            "mu_pl_err": np.sqrt(s2 / det), "ebv_pl": (s0 * t1 - s1 * t0) / det,
                            "ebv_pl_err": np.sqrt(s0 / det), "n_pl": ok.sum(1)})
    out.loc[~good, ["mu_pl", "mu_pl_err", "ebv_pl", "ebv_pl_err"]] = np.nan
    return out


def add_pl(t: pd.DataFrame) -> pd.DataFrame:
    """Attach infer_pl columns (bias-subtracted DR4 P-L coefficients) to the comparison table."""
    coef = pd.read_csv(RESULTS / "m0_parallax_fits.csv").query(f"case == '{PL_CASE}'")
    pl = infer_pl(pd.read_csv(INPUTS / "guo2025_tablea1.csv"), coef)
    t = t.drop(columns=[c for c in pl.columns if c != "name" and c in t])
    t = t.merge(pl, on="name", how="left")
    t["mu_dr4"] = 5.0 * np.log10(t.d_dr4) - 5.0
    return t


def fetch() -> pd.DataFrame:
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from dustmaps.bayestar import BayestarQuery
    from dustmaps.sfd import SFDQuery

    # dr4_sample.parquet is not in git; P2_RESULTS points at the main checkout when run from a worktree
    pq = next(p for p in (RESULTS / "dr4_sample.parquet",
                          Path(os.environ.get("P2_RESULTS", RESULTS)) / "dr4_sample.parquet") if p.exists())
    t = build_targets(pd.read_csv(INPUTS / "guo2025_tablea1.csv"), pd.read_parquet(pq))
    b19 = BayestarQuery(map_fname=str(MAPS / "bayestar" / "bayestar2019.h5"))

    def at(d):
        return SkyCoord(l=t.l.to_numpy() * u.deg, b=t.b.to_numpy() * u.deg,
                        distance=np.asarray(d, float) * u.pc, frame="galactic")

    for tag, d in (("dr3", t.d_dr3), ("dr4", t.d_dr4)):
        p, flags = b19(at(d), mode="percentile", pct=PCT, return_flags=True)
        for k, name in enumerate(("p16", "p50", "p84")):
            t[f"b19_{tag}_{name}"] = np.asarray(p)[:, k]
        t[f"b19_{tag}_sd"] = np.std(np.asarray(b19(at(d), mode="samples")), axis=1)
        t[f"b19_{tag}_reliable"] = np.asarray(flags["reliable_dist"]) & np.asarray(flags["converged"])
    t["b19_dr4_lo"] = np.asarray(b19(at(t.d_dr4_lo), mode="median"))
    t["b19_dr4_hi"] = np.asarray(b19(at(t.d_dr4_hi), mode="median"))
    t["sfd"] = np.asarray(SFDQuery(map_dir=str(MAPS / "sfd"))(at(t.d_dr4)))
    if E23_FILE.exists():
        from dustmaps.edenhofer2023 import Edenhofer2023Query
        q = Edenhofer2023Query(map_fname=str(E23_FILE), integrated=True)
        ok = (t.d_dr4 < E23_MAX_PC).to_numpy()
        c = at(t.d_dr4)[ok]
        # the integrated std needs the 19 GB samples file, so only the posterior mean is kept
        t.loc[ok, "ebv_e23"] = E23_TO_EBV * np.asarray(q(c, mode="mean"))
    t = add_pl(t)
    t.to_csv(OUT, index=False, float_format="%.6g")
    return t


def robust(x) -> dict:
    """Median, 1.4826 MAD and count of the finite values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "median": np.nan, "mad_sigma": np.nan}
    med = float(np.median(x))
    return {"n": int(len(x)), "median": med, "mad_sigma": float(1.4826 * np.median(np.abs(x - med)))}


def distance_trend(d_pc, dy, nbin: int = NBIN) -> dict:
    """How a difference changes with distance: Spearman rank correlation, and the median and robust scatter
    in equal-count distance bins (``near`` and ``far`` are the first and last bin)."""
    from scipy.stats import spearmanr

    d, dy = np.asarray(d_pc, float) / 1e3, np.asarray(dy, float)
    ok = np.isfinite(d) & np.isfinite(dy)
    d, dy = d[ok], dy[ok]
    if len(d) < 2 * nbin:
        return {"n": int(len(d))}
    rho = spearmanr(d, dy)
    edges = np.quantile(d, np.linspace(0, 1, nbin + 1))
    idx = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, nbin - 1)
    bins = [{"d_kpc": float(np.median(d[idx == k])), **robust(dy[idx == k])} for k in range(nbin)]
    return {"n": int(len(d)), "spearman": float(rho.statistic), "p_value": float(rho.pvalue),
            "near": bins[0], "far": bins[-1], "bins": bins}


def summarize(t: pd.DataFrame) -> dict:
    """Differences (other - Table A.1), each in E(B-V) mag; `scale_*` = median ratio other/Table A.1."""
    a = t.ebv_a1.to_numpy()
    out = {"n": int(len(t))}
    cols = {"b19_dr3_native": t.b19_dr3_p50, "b19_dr4_native": t.b19_dr4_p50,
            "b19_dr4_x0.884": B19_TO_EBV * t.b19_dr4_p50, "gsp": t.ebv_gsp, "sfd": t.sfd}
    if "ebv_e23" in t:
        cols["e23"] = t.ebv_e23
    for k, v in cols.items():
        v = v.to_numpy(float)
        out[k] = robust(v - a)
        ok = np.isfinite(v) & (a > 0.05)
        out[k]["scale"] = float(np.median(v[ok] / a[ok])) if ok.any() else np.nan
    # how much of the map's own error bar the DR3 -> DR4 distance change moves E(B-V)
    out["dr4_minus_dr3_native"] = robust(t.b19_dr4_p50 - t.b19_dr3_p50)
    out["frac_changed_gt_0.02"] = float(np.mean(np.abs(t.b19_dr4_p50 - t.b19_dr3_p50) > 0.02 + 1e-6))  # map values step by 0.01
    out["vs_distance"] = {k: distance_trend(t.d_dr4, np.asarray(v, float) - a) for k, v in
                          {**cols, **({"pl": t.ebv_pl} if "ebv_pl" in t else {})}.items()
                          if k not in ("b19_dr3_native", "b19_dr4_x0.884")}
    if "mu_pl" in t:
        out["vs_distance"]["mu_pl"] = distance_trend(t.d_dr4, t.mu_pl - t.mu_dr4)
    if "b" in t:                                   # where the stars sit relative to the dust layer
        z = t.d_dr4 * np.sin(np.radians(t.b))
        p5, p50, p95 = np.percentile(t.d_dr4, [5, 50, 95])
        out["geometry"] = {"d_kpc_p05": p5 / 1e3, "d_kpc_median": p50 / 1e3, "d_kpc_p95": p95 / 1e3,
                           "abs_z_pc_median": float(np.median(np.abs(z))),
                           "pct_abs_b_lt_10": float(100 * np.mean(np.abs(t.b) < 10)),
                           "pct_beyond_e23": float(100 * np.mean(t.d_dr4 >= E23_MAX_PC))}
    if "ebv_pl" in t:                              # P-L photometric E(B-V) and distance modulus (infer_pl)
        d = (t.ebv_pl - t.ebv_a1).to_numpy(float)
        ok = np.isfinite(d)
        pl = {"minus_a1": robust(d), "ebv_formal_err_median": float(np.nanmedian(t.ebv_pl_err)),
              "corr_a1": float(np.corrcoef(t.ebv_pl[ok], a[ok])[0, 1]),
              "resid_corr_gsp": float(np.corrcoef(d[ok], (t.ebv_gsp - t.ebv_a1)[ok])[0, 1]),
              "mu_minus_dr4": robust(t.mu_pl - t.mu_dr4), "mu_formal_err_median": float(np.nanmedian(t.mu_pl_err)),
              "n_bands_median": float(np.nanmedian(t.n_pl[ok]))}
        pl["dist_frac_pct"] = 100 * np.log(10) / 5 * pl["mu_minus_dr4"]["mad_sigma"]
        if "ebv_e23" in t:
            pl["minus_e23"] = robust(t.ebv_pl - t.ebv_e23)
        out["pl"] = pl
    return out


def plot(t: pd.DataFrame, path=RESULTS / "dust_compare.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summarize(t)
    a = t.ebv_a1.to_numpy()
    panels = [("Bayestar19 at DR4 distance\n(native map units)", t.b19_dr4_p50, "b19_dr4_native",
               (t.b19_dr4_p50 - t.b19_dr4_p16, t.b19_dr4_p84 - t.b19_dr4_p50)),
              ("Gaia DR4 GSP-Phot\nE(BP-RP)/%.3f" % EBPRP_PER_EBV, t.ebv_gsp, "gsp", None),
              ("SFD98 (2D, full column)", t.sfd, "sfd", None)]
    if "ebv_e23" in t and t.ebv_e23.notna().any():
        panels.insert(1, ("Edenhofer+2023 (d < 1.25 kpc)\n2.8 E / 3.1", t.ebv_e23, "e23", None))
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(3.7 * n + 0.6, 6.4), height_ratios=[3, 1.6], sharex="col",
                             layout="constrained")
    lim = (0, float(np.nanpercentile(a, 99.5)) * 1.08)
    logd = np.log10(t.d_dr4.to_numpy())
    for j, (label, y, key, yerr) in enumerate(panels):
        y = np.asarray(y, float)
        ax, rx = axes[0, j], axes[1, j]
        if yerr is not None:
            ax.errorbar(a, y, yerr=[np.asarray(e, float) for e in yerr], xerr=t.ebv_a1_err, fmt="none",
                        ecolor="0.75", elinewidth=0.4, zorder=1)
        sc = ax.scatter(a, y, c=logd, s=6, cmap="viridis", vmin=2.5, vmax=3.7, zorder=2, rasterized=True)
        ax.plot(lim, lim, "k-", lw=0.8)
        if key == "b19_dr4_native":
            ax.plot(lim, [v / B19_TO_EBV for v in lim], "k:", lw=0.8, label="y = x / 0.884")
            ax.legend(fontsize=7, loc="upper left")
        r = s[key]
        ax.set_title(label, fontsize=9)
        ax.text(0.97, 0.04, f"N = {r['n']}\nmedian $\\Delta$ = {r['median']:+.3f}\n"
                            f"1.48 MAD = {r['mad_sigma']:.3f}\nmedian ratio = {r['scale']:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
        ax.set_xlim(lim); ax.set_ylim(lim[0], lim[1] * (1.6 if key == "sfd" else 1.0))
        rx.scatter(a, y - a, c=logd, s=5, cmap="viridis", vmin=2.5, vmax=3.7, rasterized=True)
        rx.axhline(0, c="k", lw=0.8)
        rx.set_ylim(-0.35, 0.6 if key == "sfd" else 0.35)
    axes[0, 0].set_ylabel("comparison E(B-V) (mag)")
    axes[1, 0].set_ylabel("comparison - Table A.1")
    fig.supxlabel("E(B-V) used in the fits (Guo+2025 Table A.1, mag)", fontsize=10)
    cb = fig.colorbar(sc, ax=axes, pad=0.01, fraction=0.03, aspect=40)
    cb.set_label("log10 DR4 distance (pc)")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return s


def plot_vs_distance(t: pd.DataFrame, path=RESULTS / "dust_compare_vs_distance.png", nbin: int = 8):
    """Difference (comparison - Table A.1) against DR4 distance, with running medians and 16-84% bands
    in equal-count distance bins. Returns the binned medians per comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, d = t.ebv_a1.to_numpy(), t.d_dr4.to_numpy() / 1e3
    panels = [("Bayestar19 at DR4 distance (native)", t.b19_dr4_p50), ("Gaia DR4 GSP-Phot", t.ebv_gsp),
              ("SFD98 (2D)", t.sfd)]
    if "ebv_e23" in t and t.ebv_e23.notna().any():
        panels.insert(1, ("Edenhofer+2023 (d < 1.25 kpc)", t.ebv_e23))
    if "ebv_pl" in t:
        panels.insert(len(panels) - 1, ("P-L photometric", t.ebv_pl))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6), sharex=True, layout="constrained")
    out = {}
    for ax, (label, y) in zip(axes, panels):
        dy = np.asarray(y, float) - a
        ok = np.isfinite(dy)
        sc = ax.scatter(d[ok], dy[ok], c=a[ok], s=5, cmap="magma_r", vmin=0, vmax=0.8, rasterized=True)
        edges = np.quantile(d[ok], np.linspace(0, 1, min(nbin, max(2, ok.sum() // 30)) + 1))
        mid, q = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = ok & (d >= lo) & (d <= hi)
            mid.append(np.median(d[k])); q.append(np.percentile(dy[k], [16, 50, 84]))
        q = np.array(q)
        ax.fill_between(mid, q[:, 0], q[:, 2], color="C0", alpha=0.25, lw=0)
        ax.plot(mid, q[:, 1], "o-", color="C0", ms=3, lw=1.2)
        ax.axhline(0, c="k", lw=0.8)
        ax.set_xscale("log"); ax.set_title(label, fontsize=9)
        ax.set_xticks([0.5, 1, 2, 4], labels=["0.5", "1", "2", "4"]); ax.set_xticks([], minor=True)
        ax.set_ylim((-0.2, 1.2) if label.startswith("SFD") else (-0.3, 0.3))
        ax.set_xlabel("DR4 distance (kpc)")
        out[label] = {"d_kpc": [float(v) for v in mid], "median": [float(v) for v in q[:, 1]]}
    axes[0].set_ylabel("comparison - Table A.1 E(B-V) (mag)")
    fig.colorbar(sc, ax=axes, pad=0.01, fraction=0.02, aspect=30).set_label("Table A.1 E(B-V)")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plot"
    if cmd == "fetch":
        tab = fetch()
    elif cmd == "infer":                       # recompute only the P-L columns of an existing table
        tab = add_pl(pd.read_csv(OUT))
        tab.to_csv(OUT, index=False, float_format="%.6g")
    else:
        tab = pd.read_csv(OUT)
    summ = plot(tab)
    plot_vs_distance(tab)
    (RESULTS / "dust_compare.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
