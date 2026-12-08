"""Figures for the P2 paper -> paper/figures/*.pdf (and .png previews).

    uv run python p2_dsct_pl_relations/paper/make_figures.py [fig1 fig2 fig3 fig4 fig5 fig6]

Fit lines and coefficients are read from the committed results/*.csv (the same cells the macros read).
Per-star points need the cached Parquet files (results/dr4_sample.parquet, dr3_match_tablea1.parquet,
control_dr4_vs_dr3.parquet); no fit is rerun and nothing is fetched. fig5 and fig6 need only results/dust_compare.csv.

Colour is assigned by job: DR3 orange, DR4 blue, DR4 + floor aqua, metallicity cases green/magenta/violet
(categorical, fixed order, checked for colour-vision separation); [M/H] uses a blue-grey-red diverging
map centred on the fit's pivot. Every series also differs by marker or line style.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
RESULTS = P2 / "results"
FIG = HERE / "figures"
sys.path.insert(0, str(P2 / "scripts"))
warnings.filterwarnings("ignore")

import model  # noqa: E402
from exp_common import build_full  # noqa: E402
from p2exp import robust_sd  # noqa: E402

BANDS = ["g", "r", "i", "z", "y", "J", "H", "Ks", "W1", "W2", "W3"]
LABEL = {"Ks": r"$K_s$", "W1": r"$W1$", "W2": r"$W2$", "W3": r"$W3$", "G": r"$G$", "BP": r"$G_{\rm BP}$",
         "RP": r"$G_{\rm RP}$", "WG": r"$W_G$", **{b: f"${b}$" for b in "grizyJH"}}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
C_DR4, C_DR3, C_FLOOR, C_HADS = "#257de0", "#f47230", "#00b894", "#f2a600"
C_LAMOST, C_XPSAME, C_XPALL = "#008a17", "#ee7fac", "#6a4ce2"
C_PTS = "#9a9a9a"
MH_CMAP = LinearSegmentedColormap.from_list("mh", ["#0e3d7e", "#519ced", "#d4d4d4", "#f18a59", "#a11d1e"])
PIVOT, FEH_LO, FEH_HI = -0.1, -1.5, 0.8          # scripts/exp3_metallicity.py
P0 = model.P0_HOURS

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.top": True, "ytick.right": True,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42, "lines.linewidth": 1.2,
})


def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", (FIG / f"{name}.pdf").relative_to(P2))


def coeffs(csv: str, case: str) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / csv)
    return df[df.case == case].set_index("band")


# ------------------------------------------------------------------ Figure 1
def fig_pl_grid(d, s, both) -> None:
    dr4 = coeffs("m0_parallax_fits.csv", "DR4 bias")
    dr3 = coeffs("m0_parallax_fits.csv", "DR3 Z5")
    g14 = coeffs("exp2_gaia_bands.csv", "11 + G BP RP")
    gwg = coeffs("exp2_gaia_bands.csv", "11 + WG")
    order = BANDS + ["G", "BP", "RP", "WG"]
    Rext = dict(zip(BANDS + ["G", "BP", "RP"], model.ext_coeff(BANDS + ["G", "BP", "RP"], 3.1)), WG=0.0)
    idx = np.flatnonzero(both)
    st = s.iloc[idx]
    mu = 10 - 5 * np.log10(st.p4c.to_numpy())
    logp = np.log10(st.period_h.to_numpy() / P0)
    mh = st.mh_gspphot.clip(FEH_LO, FEH_HI).to_numpy()
    hads = (st.type == "HADS").to_numpy()
    pos = pd.Series(np.arange(len(idx)), index=idx)
    norm = TwoSlopeNorm(vmin=-0.7, vcenter=PIVOT, vmax=0.5)

    fig = plt.figure(figsize=(7.1, 7.6))
    outer = fig.add_gridspec(3, 5, hspace=0.16, wspace=0.07, left=0.07, right=0.985, top=0.925, bottom=0.115)
    xl = np.array([np.log10(0.8 / P0), np.log10(5.4 / P0)])
    sc = None
    for k, b in enumerate(order):
        r, c = divmod(k, 5)
        inner = outer[r, c].subgridspec(2, 1, height_ratios=[3, 1.15], hspace=0)
        ax, rx = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        if b in BANDS:
            o = d.obs[(d.obs.band == b) & d.obs.star.isin(idx)]
            j, m = pos.loc[o.star].to_numpy(), o.mag.to_numpy()
            fit = dr4.loc[b]
        else:
            col = {"G": st.g_mag, "BP": st.bp_mag, "RP": st.rp_mag,
                   "WG": st.g_mag - model.WG_COEFF * (st.bp_mag - st.rp_mag)}[b].to_numpy()
            j = np.flatnonzero(np.isfinite(col))
            m = col[j]
            fit = (gwg if b == "WG" else g14).loc[b]
        M = m - mu[j] - Rext[b] * st.ebv.to_numpy()[j]
        x = logp[j]
        res = M - (fit.M0 + fit.alpha * x)
        h = hads[j]
        ax.scatter(x[~h], M[~h], s=1.6, c=C_PTS, lw=0, alpha=0.55, rasterized=True)
        ax.scatter(x[h], M[h], s=5, marker="D", facecolors="none", edgecolors=C_HADS, lw=0.55, rasterized=True)
        if b in BANDS:
            a, m0, _ = model.TABLE2[b]
            ax.plot(xl, m0 + a * xl, color=INK, lw=0.9, ls=":", zorder=4)
            ax.plot(xl, dr3.loc[b].M0 + dr3.loc[b].alpha * xl, color=C_DR3, lw=1.1, ls="--", zorder=5)
        ax.plot(xl, fit.M0 + fit.alpha * xl, color=C_DR4, lw=1.3, zorder=6)
        ax.set_xlim(xl)
        ax.set_ylim(fit.M0 + 2.25, fit.M0 - 2.05)
        ax.text(0.05, 0.93, LABEL[b], transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK)
        ax.text(0.96, 0.05, rf"$\alpha={fit.alpha:.2f}$" + "\n" + rf"$s={fit.sigma_int:.2f}$", transform=ax.transAxes,
                va="bottom", ha="right", fontsize=6.5, color=INK2, linespacing=1.1)
        ok = np.isfinite(mh[j])
        sc = rx.scatter(x[ok], res[ok], s=1.8, c=mh[j][ok], cmap=MH_CMAP, norm=norm, lw=0, rasterized=True)
        rx.axhline(0, color=INK2, lw=0.5)
        rx.set_xlim(xl)
        rx.set_ylim(1.15, -1.15)
        ticks = np.array([1, 2, 3, 5])
        for a_ in (ax, rx):
            a_.set_xticks(np.log10(ticks / P0))
            a_.set_xticks(np.log10(np.array([0.9, 1.5, 2.5, 4]) / P0), minor=True)
            a_.tick_params(length=2.5)
            if c:
                a_.set_yticklabels([])
        ax.set_xticklabels([])
        rx.set_xticklabels([str(t) for t in ticks] if r == 2 else [])
        rx.set_yticks([-1, 0, 1])
        if c == 0:
            ax.set_ylabel(r"$M$ (mag)", labelpad=2)
            rx.set_ylabel(r"$\Delta M$", labelpad=2)
        # each panel spans the same range about its own zero point, so only the left column carries tick labels
        ax.text(0.05, 0.05, rf"$M_0={fit.M0:.2f}$", transform=ax.transAxes, va="bottom", ha="left",
                fontsize=6.5, color=INK2)
    fig.text(0.53, 0.068, "Period (h)", ha="center", va="center", fontsize=8, color=INK)
    hnd = [plt.Line2D([], [], color=C_DR4, lw=1.3, label="DR4, bias subtracted (this work)"),
           plt.Line2D([], [], color=C_DR3, lw=1.1, ls="--", label=r"DR3, $Z_5$ subtracted (this work)"),
           plt.Line2D([], [], color=INK, lw=0.9, ls=":", label="Guo et al. (2025)"),
           plt.Line2D([], [], color=C_PTS, marker="o", ms=2.5, lw=0, label=r"$\delta$ Sct"),
           plt.Line2D([], [], color=C_HADS, marker="D", ms=3.5, mfc="none", lw=0, label="HADS")]
    fig.legend(handles=hnd, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 0.975), handlelength=2.2,
               columnspacing=1.4, handletextpad=0.5)
    cax = fig.add_axes([0.33, 0.032, 0.40, 0.011])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_label(r"Gaia XP [M/H] (residual strips)", fontsize=7, labelpad=1)
    cb.ax.tick_params(length=2, labelsize=6.5)
    cb.outline.set_linewidth(0.4)
    save(fig, "fig1_pl_grid")


# ------------------------------------------------------------------ Figure 2
def fig_coeffs() -> None:
    lam = model.LAMBDA_EFF
    x11 = np.array([lam[b] for b in BANDS])
    m0 = "m0_parallax_fits.csv"
    series = {
        "dr3raw": (coeffs(m0, "DR3 raw"), dict(color=C_DR3, marker="o", mfc="white", ls="none", label="DR3, raw parallax")),
        "dr3": (coeffs(m0, "DR3 Z5"), dict(color=C_DR3, marker="o", ls="-", label=r"DR3, $Z_5$ subtracted")),
        "dr4raw": (coeffs(m0, "DR4 raw"), dict(color=C_DR4, marker="s", mfc="white", ls="none", label="DR4, raw parallax")),
        "dr4": (coeffs(m0, "DR4 bias"), dict(color=C_DR4, marker="s", ls="-", label="DR4, bias subtracted")),
        "floor": (coeffs("exp1c_cut_refit.csv", "DR4 all f=15"),
                  dict(color=C_FLOOR, marker="^", ls="-", label=r"DR4, bias subtracted, $+15\,\mu$as floor")),
        "xp": (coeffs("exp3_feh_fits.csv", "all XP mh_gspphot"),
               dict(color=C_XPALL, marker="D", ls="-", label="DR4, bias subtracted, XP [M/H] term")),
    }
    guo = pd.DataFrame(model.TABLE2, index=["alpha", "M0", "sigma_int"]).T
    g14 = coeffs("exp2_gaia_bands.csv", "11 + G BP RP")
    off = {"dr3raw": 0.955, "dr3": 0.97, "dr4raw": 1.045, "dr4": 1.0, "floor": 1.03, "xp": 1.06}

    fig, axes = plt.subplots(3, 1, figsize=(3.45, 6.6), sharex=True, gridspec_kw=dict(hspace=0.06, height_ratios=[1, 1.15, 1]))
    kw = dict(ms=3.2, lw=0.8, elinewidth=0.6, capsize=0, mew=0.7)

    def draw(ax, key, col, err, ref=None):
        df, st = series[key]
        y = df.loc[BANDS, col].to_numpy() - (ref if ref is not None else 0)
        e = df.loc[BANDS, err].to_numpy()
        ax.errorbar(x11 * off[key], y, e, **{**kw, **st})

    ax = axes[0]
    ax.plot(x11, guo.loc[BANDS, "alpha"], color=INK, ls=":", marker="x", ms=3.5, lw=0.9, mew=0.8, label="Guo et al. (2025)")
    for key in ("dr3", "dr4", "floor", "xp"):
        draw(ax, key, "alpha", "alpha_sd")
    gb = ["BP", "G", "RP"]
    ax.errorbar([lam[b] for b in gb], g14.loc[gb, "alpha"], g14.loc[gb, "alpha_sd"], color=C_DR4, marker="*", ms=6,
                mfc="white", ls="none", elinewidth=0.6, mew=0.7, label=r"DR4: $G_{\rm BP}$, $G$, $G_{\rm RP}$")
    ax.set_ylabel(r"Slope $\alpha$")
    ax.set_ylim(-3.62, -2.72)

    ax = axes[1]
    ref = guo.loc[BANDS, "M0"].to_numpy()
    ax.axhline(0, color=INK, ls=":", lw=0.9)
    for key in ("dr3raw", "dr4raw", "dr3", "dr4", "floor"):
        draw(ax, key, "M0", "M0_sd", ref)
    ax.set_ylabel(r"$M_0-M_0^{\rm Guo+25}$ (mag)")
    ax.set_ylim(-0.26, 0.085)
    ax.annotate("raw parallaxes", xy=(1.9, -0.10), xytext=(0.9, -0.155), fontsize=6.5, color=INK2, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2))
    ax.annotate("", xy=(1.9, -0.195), xytext=(1.2, -0.163), arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2))

    ax = axes[2]
    ax.plot(x11, guo.loc[BANDS, "sigma_int"], color=INK, ls=":", marker="x", ms=3.5, lw=0.9, mew=0.8)
    for key in ("dr3", "dr4", "floor", "xp"):
        draw(ax, key, "sigma_int", "sigma_int_sd")
    ax.errorbar([lam[b] for b in gb], g14.loc[gb, "sigma_int"], g14.loc[gb, "sigma_int_sd"], color=C_DR4, marker="*",
                ms=6, mfc="white", ls="none", elinewidth=0.6, mew=0.7)
    ax.set_ylabel(r"Scatter $s$ (mag)")
    ax.set_ylim(0.07, 0.37)
    ax.set_xscale("log")
    ax.set_xlim(0.42, 14)
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.set_xlabel(r"Effective wavelength ($\mu$m)")
    for a in axes:
        a.grid(axis="y", color=GRID, lw=0.4)
        a.set_axisbelow(True)
        a.tick_params(length=2.5)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks(x11)
    top.set_xticklabels([LABEL[b] for b in BANDS], fontsize=6.5)
    top.tick_params(length=2, pad=1)
    top.minorticks_off()
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    seen, hh, ll = set(), [], []
    order = ["Guo et al. (2025)", "DR3, raw parallax", r"DR3, $Z_5$ subtracted", "DR4, raw parallax",
             "DR4, bias subtracted", r"DR4, bias subtracted, $+15\,\mu$as floor",
             "DR4, bias subtracted, XP [M/H] term", r"DR4: $G_{\rm BP}$, $G$, $G_{\rm RP}$"]
    lut = dict(zip(l0 + l1, h0 + h1))
    for lab in order:
        if lab in lut and lab not in seen:
            seen.add(lab); hh.append(lut[lab]); ll.append(lab)  # noqa: E702
    fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.53, 0.905), ncol=2, columnspacing=1.0, handlelength=1.8,
               handletextpad=0.4, fontsize=6.5)
    for a, t, (px, py, va) in zip(axes, "abc", ((0.975, 0.93, "top"), (0.975, 0.93, "top"), (0.975, 0.06, "bottom"))):
        a.text(px, py, f"({t})", transform=a.transAxes, ha="right", va=va, fontsize=8, color=INK)
    save(fig, "fig2_coefficients")


# ------------------------------------------------------------------ Figure 3
def fig_parallax(d, s, both) -> None:
    from exp1_pulls import load_control
    pg = pd.read_csv(RESULTS / "exp1_pull_by_G.csv")
    edges = [11.0, 12, 13, 14, 15, 16.0]
    mid = np.array([11.6, 12.5, 13.5, 14.5, 15.4])
    bins = ["(0, 12]", "(12, 13]", "(13, 14]", "(14, 15]", "(15, 22]"]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.3), gridspec_kw=dict(hspace=0.24, wspace=0.24))
    for a in axes.ravel():
        a.grid(color=GRID, lw=0.4)
        a.set_axisbelow(True)
        a.tick_params(length=2.5)
        a.set_xlim(10.6, 16.1)
        a.set_xlabel(r"$G$ (mag)")

    # (a) error ratio
    ax = axes[0, 0]
    has = s.plx4.notna() & s.e3.notna()
    r = (s.e4 / s.e3)[has]
    g = s.g_mag[has]
    ax.scatter(g, r, s=2, c=C_PTS, lw=0, alpha=0.6, rasterized=True)
    gb = pd.cut(g, [0, 12, 13, 14, 15, 22])
    med = r.groupby(gb, observed=True).median().to_numpy()
    ax.plot(mid, med, color=C_DR4, marker="s", ms=4, lw=1.2, label=r"$\delta$ Sct, median")
    cc = pg[pg["sample"] == "control all"].set_index("bin").loc[bins, "e4_over_e3"]
    ax.plot(mid, cc, color=INK, marker="o", mfc="white", ms=3.5, lw=0.9, ls="--", label="control, median")
    ax.axhline(np.sqrt(34 / 66), color=INK2, lw=0.6, ls=":")
    ax.text(10.75, np.sqrt(34 / 66) + 0.012, r"$(34/66)^{1/2}$", fontsize=6.5, color=INK2, va="bottom")
    ax.set_ylim(0.3, 1.05)
    ax.set_ylabel(r"$\sigma_\varpi^{\rm DR4}/\sigma_\varpi^{\rm DR3}$")
    ax.legend(loc="upper left", handlelength=2)

    # (b) zero-point corrections
    ax = axes[0, 1]
    ok = s.bias4.notna()
    ax.scatter(s.g_mag[s.z5.notna()], 1e3 * s.z5[s.z5.notna()], s=2.5, c=C_DR3, lw=0, alpha=0.6, marker="o", rasterized=True)
    ax.scatter(s.g_mag[ok], 1e3 * s.bias4[ok], s=2.5, c=C_DR4, lw=0, alpha=0.6, marker="s", rasterized=True)
    ax.axhline(0, color=INK2, lw=0.5)
    hnd = [plt.Line2D([], [], color=C_DR3, marker="o", ms=3.5, lw=0, label=r"DR3 $Z_5$ (Lindegren et al. 2021)"),
           plt.Line2D([], [], color=C_DR4, marker="s", ms=3.5, lw=0, label="DR4 tentative_parallax_bias")]
    ax.legend(handles=hnd, loc="lower left", bbox_to_anchor=(0.09, 0.0), handletextpad=0.3)
    ax.set_ylim(-84, 6)
    ax.set_ylabel(r"Parallax bias ($\mu$as)")

    # (c) corrected difference
    ax = axes[1, 0]
    b = s[both]
    diff = 1e3 * b["diff"]
    clean = ((b.ruwe4 < 1.4) & (b.ruwe3 < 1.4) & b.astrometric_params.isin([31, 95])).to_numpy()
    ax.scatter(b.g_mag[~clean], diff[~clean], s=5, marker="x", c=C_HADS, lw=0.5, alpha=0.9, rasterized=True,
               label=r"RUWE $\geq 1.4$ or not 5/6-parameter")
    ax.scatter(b.g_mag[clean], diff[clean], s=2, c=C_PTS, lw=0, alpha=0.6, rasterized=True)
    gb = pd.cut(b.g_mag, [0, 12, 13, 14, 15, 22])
    grp = diff.groupby(gb, observed=True)
    med = grp.median().to_numpy()
    wid = grp.apply(lambda x: robust_sd(x.to_numpy())).to_numpy()
    nest = (1e3 * np.sqrt(np.clip(b.e3**2 - b.e4**2, 0, None))).groupby(gb, observed=True).median().to_numpy()
    ax.plot(mid, med, color=C_DR4, marker="s", ms=4, lw=1.2, label="median")
    ax.fill_between(mid, med - wid, med + wid, color=C_DR4, alpha=0.16, lw=0, label=r"observed $\pm1\sigma$ (robust)")
    ax.plot(mid, med + nest, color=INK, lw=0.9, ls="--", label=r"expected $\pm(\sigma_3^2-\sigma_4^2)^{1/2}$")
    ax.plot(mid, med - nest, color=INK, lw=0.9, ls="--")
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_ylim(-135, 235)
    ax.set_ylabel(r"$(\varpi_4-b_4)-(\varpi_3-Z_5)$ ($\mu$as)")
    ax.legend(loc="upper center", handlelength=2, ncol=2, columnspacing=1.0, fontsize=6.3)

    # (d) pull widths
    ax = axes[1, 1]
    spec = [("dSct all", C_DR4, "s", "-", C_DR4, r"$\delta$ Sct, all", -0.09),
            ("dSct clean", C_DR4, "s", "--", "white", r"$\delta$ Sct, clean", -0.03),
            ("control all", INK, "o", "-", INK, "control, all", 0.03),
            ("control clean", INK, "o", "--", "white", "control, clean", 0.09)]
    for samp, col, mk, ls, mfc, lab, dx in spec:
        t = pg[pg["sample"] == samp].set_index("bin").loc[bins]
        ax.errorbar(mid + dx, t.pull_indep, t.pull_indep * t.pull_se_rel, color=col, marker=mk, ms=3.8, mfc=mfc, ls=ls,
                    lw=0.9, elinewidth=0.6, mew=0.7, label=lab)
    rr = pg[pg["sample"] == "control all"].set_index("bin").loc[bins, "e4_over_e3"].to_numpy()
    exp = np.sqrt((1 - rr**2) / (1 + rr**2))
    ax.stairs(exp, edges, color=C_FLOOR, lw=1.3, baseline=None)
    ax.text(15.95, exp[-1] - 0.05, "nested data, correct errors", color=INK, fontsize=6.5, ha="right", va="top")
    ax.axhline(1, color=INK2, lw=0.6, ls=":")
    ax.text(15.95, 1.03, "independent errors", color=INK2, fontsize=6.5, ha="right", va="bottom")
    ax.set_ylim(0.3, 2.45)
    ax.set_ylabel(r"Width of difference / $(\sigma_3^2+\sigma_4^2)^{1/2}$")
    ax.legend(loc="upper right", ncol=2, columnspacing=1.0, handlelength=2.2)
    for a, t in zip(axes.ravel(), "abcd"):
        a.text(0.03, 0.04, f"({t})", transform=a.transAxes, ha="left", va="bottom", fontsize=8, color=INK)
    save(fig, "fig3_parallax")


# ------------------------------------------------------------------ Figure 4
def fig_metallicity(d, s, both) -> None:
    lam = model.LAMBDA_EFF
    x11 = np.array([lam[b] for b in BANDS])
    y = s[both & s.feh.notna().to_numpy()]
    cmp_ = pd.read_csv(RESULTS / "exp3_feh_compare.csv").set_index("column")
    fig = plt.figure(figsize=(7.1, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], wspace=0.30, left=0.065, right=0.99, top=0.9, bottom=0.165)
    for k, (col, lab, colr) in enumerate((("mh_gspphot", "Gaia XP [M/H]", C_XPALL),
                                          ("mh_gspspec_calib", "Gaia RVS [M/H]", INK2))):
        ax = fig.add_subplot(gs[k])
        ok = y[col].notna()
        ax.scatter(y.feh[ok], y[col][ok], s=4, c=colr, lw=0, alpha=0.65, rasterized=True)
        ax.plot([-1.6, 0.9], [-1.6, 0.9], color=INK, lw=0.7, ls=":")
        t = cmp_.loc[col]
        ax.text(0.05, 0.95, f"$N={int(t.N)}$\n" + rf"$\rho_{{\rm S}}={t.spearman_clipped:.2f}$" + "\n"
                + rf"median $\Delta={t.median_diff:+.2f}$" + "\n" + rf"robust $\sigma={t.robust_sd:.2f}$",
                transform=ax.transAxes, va="top", ha="left", fontsize=6.5, color=INK, linespacing=1.25)
        ax.set_xlim(-1.3, 0.75)
        ax.set_ylim(-2.6, 1.3)
        ax.set_xlabel("LAMOST [Fe/H]")
        ax.set_ylabel(lab, labelpad=1)
        ax.grid(color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5)
        ax.text(0.96, 0.05, f"({'ab'[k]})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK)
    ax = fig.add_subplot(gs[2])
    f = pd.read_csv(RESULTS / "exp3_feh_fits.csv")
    for case, col, mk, mfc, lab, off in (("same-star LAMOST", C_LAMOST, "s", C_LAMOST, "LAMOST [Fe/H], 330 stars", 0.96),
                                         ("same-star XP mh_gspphot", C_XPSAME, "o", "white", "XP [M/H], same 330 stars", 1.0),
                                         ("all XP mh_gspphot", C_XPALL, "D", C_XPALL, "XP [M/H], all 1,155 stars", 1.04)):
        t = f[f.case == case].set_index("band").loc[BANDS]
        ax.errorbar(x11 * off, t.beta, t.beta_sd, color=col, marker=mk, mfc=mfc, ms=3.5, lw=0.8, elinewidth=0.6, mew=0.7,
                    label=lab)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlim(0.42, 14)
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.set_ylim(-0.3, 0.2)
    ax.set_xlabel(r"Effective wavelength ($\mu$m)")
    ax.set_ylabel(r"$\beta$ (mag dex$^{-1}$)", labelpad=1)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)
    top = ax.secondary_xaxis("top")
    top.set_xticks(x11)
    top.set_xticklabels([LABEL[b] for b in BANDS], fontsize=6.5)
    top.tick_params(length=2, pad=1)
    top.minorticks_off()
    ax.legend(loc="upper left", handlelength=2, fontsize=6.5)
    ax.text(0.975, 0.05, "(c)", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK)
    save(fig, "fig4_metallicity")


def fig_dust() -> None:
    """E(B-V) used in the fits against four other estimates at each star's position and DR4 distance.

    Reads results/dust_compare.csv (scripts/dust_compare.py); needs no Parquet file.
    """
    import dust_compare as dc

    t = pd.read_csv(RESULTS / "dust_compare.csv")
    summ = dc.summarize(t)
    a = t.ebv_a1.to_numpy()
    dkpc = t.d_dr4.to_numpy() / 1e3
    panels = [("(a) Bayestar19 at DR4 distance", t.b19_dr4_p50, summ["b19_dr4_native"]),
              ("(b) Edenhofer+2024, $d<1.25$ kpc", t.ebv_e23, summ["e23"]),
              ("(c) Gaia DR4 GSP-Phot", t.ebv_gsp, summ["gsp"]),
              ("(d) P\u2013L photometric (this work)", t.ebv_pl, summ["pl"]["minus_a1"])]
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.25), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.06, wspace=0.07))
    lim = (0.0, 1.05)
    order = np.argsort(-dkpc)                       # nearest stars drawn last
    for j, (title, y, r) in enumerate(panels):
        y = np.asarray(y, float)
        ax, rx = axes[0, j], axes[1, j]
        kw = dict(c=dkpc[order], s=2.2, cmap="viridis_r", vmin=0.4, vmax=3.0, lw=0, rasterized=True)
        sc = ax.scatter(a[order], y[order], **kw)
        rx.scatter(a[order], (y - a)[order], **kw)
        ax.plot(lim, lim, color=INK, lw=0.6)
        rx.axhline(0, color=INK, lw=0.6)
        ax.set_title(title, fontsize=6.5, pad=3)
        n_tex = f"{r['n']:,}".replace(",", "{,}")
        ax.text(0.04, 0.96, f"$N={n_tex}$\nmedian $\\Delta={r['median']:+.3f}$\n$\\sigma_{{\\rm MAD}}={r['mad_sigma']:.3f}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        ax.set_xlim(lim); ax.set_ylim(lim); rx.set_ylim(-0.3, 0.3)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); rx.set_yticks([-0.2, 0, 0.2])
        if j:
            ax.set_yticklabels([]); rx.set_yticklabels([])
    axes[0, 0].set_ylabel("comparison $E(B-V)$ (mag)")
    axes[1, 0].set_ylabel("$\\Delta$ (mag)")
    fig.text(0.5, 0.005, "$E(B-V)$ adopted in the P\u2013L fits (G25 Table A.1; mag)", ha="center", va="bottom",
             fontsize=8, color=INK)
    cb = fig.colorbar(sc, ax=axes, pad=0.012, fraction=0.022, aspect=32)
    cb.set_label("DR4 distance (kpc)", fontsize=7)
    cb.outline.set_linewidth(0.4)
    save(fig, "fig5_dust")


def fig_dust_distance() -> None:
    """Differences of Figure 5, and the P-L photometric distance modulus, against DR4 distance.

    Reads results/dust_compare.csv; the binned medians are the ones summarised in results/dust_compare.json.
    """
    import dust_compare as dc

    t = pd.read_csv(RESULTS / "dust_compare.csv")
    a, d = t.ebv_a1.to_numpy(), t.d_dr4.to_numpy() / 1e3
    panels = [("(a) Bayestar19 at DR4 distance", t.b19_dr4_p50 - a, (-0.3, 0.3)),
              ("(b) Edenhofer+2024", t.ebv_e23 - a, (-0.3, 0.3)),
              ("(c) Gaia DR4 GSP-Phot", t.ebv_gsp - a, (-0.3, 0.3)),
              ("(d) SFD98 (2D, full column)", t.sfd - a, (-0.2, 1.2)),
              ("(e) P\u2013L photometric $E(B-V)$", t.ebv_pl - a, (-0.3, 0.3)),
              ("(f) P\u2013L photometric $\\mu$ minus DR4", t.mu_pl - t.mu_dr4, (-0.9, 0.9))]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.3), sharex=True, gridspec_kw=dict(hspace=0.22, wspace=0.26))
    order = np.argsort(a)
    for ax, (title, dy, ylim) in zip(axes.ravel(), panels):
        dy = np.asarray(dy, float)
        sc = ax.scatter(d[order], dy[order], c=a[order], s=2.2, cmap="magma_r", vmin=0, vmax=0.8, lw=0,
                        rasterized=True)
        tr = dc.distance_trend(t.d_dr4, dy)
        x = [b["d_kpc"] for b in tr["bins"]]
        med = np.array([b["median"] for b in tr["bins"]]); sd = np.array([b["mad_sigma"] for b in tr["bins"]])
        ax.fill_between(x, med - sd, med + sd, color=C_DR4, alpha=0.25, lw=0)
        ax.plot(x, med, "o-", color=C_DR4, ms=2.5, lw=1.0)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xscale("log"); ax.set_xlim(0.4, 4.2); ax.set_ylim(ylim)
        ax.set_xticks([0.5, 1, 2, 4], labels=["0.5", "1", "2", "4"]); ax.set_xticks([], minor=True)
        ax.set_title(title, fontsize=7, pad=3)
        ax.text(0.04, 0.95, f"$\\rho_s={tr['spearman']:+.2f}$", transform=ax.transAxes, ha="left", va="top",
                fontsize=6.5, color=INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    for ax in axes[1]:
        ax.set_xlabel("DR4 distance (kpc)")
    axes[0, 0].set_ylabel("$\\Delta E(B-V)$ (mag)")
    axes[1, 0].set_ylabel("$\\Delta E(B-V)$ (mag)")
    axes[1, 2].set_ylabel("$\\Delta\\mu$ (mag)", labelpad=1)
    cb = fig.colorbar(sc, ax=axes, pad=0.012, fraction=0.022, aspect=36)
    cb.set_label("adopted $E(B-V)$ (mag)", fontsize=7)
    cb.outline.set_linewidth(0.4)
    save(fig, "fig6_dust_distance")


if __name__ == "__main__":
    which = set(sys.argv[1:]) or {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6"}
    if "fig5" in which:
        fig_dust()
    if "fig6" in which:
        fig_dust_distance()
    if not which - {"fig5", "fig6"}:
        raise SystemExit(0)
    d, s, both = build_full()
    if "fig1" in which:
        fig_pl_grid(d, s, both)
    if "fig2" in which:
        fig_coeffs()
    if "fig3" in which:
        fig_parallax(d, s, both)
    if "fig4" in which:
        fig_metallicity(d, s, both)
