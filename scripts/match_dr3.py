"""Task 2a: DR3 counterparts for the Table A.1 stars by position (ESA TAP upload, gaiadr3.gaia_source).

Cone radius 3 arcsec around the TMTS J2000 positions; keep every candidate, then pick the nearest
(propagated to J2000 would need the PM we only have after the match, so nearest at J2016 is used and the
count of candidates inside 3'' and the G gap to the next one are reported).
    uv run python p2_dsct_pl_relations/scripts/match_dr3.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from p2common import INPUTS, RESULTS, norm_name

RADIUS_ARCSEC = 3.0
ADQL = f"""
SELECT u.name, g.source_id AS dr3_source_id, g.ra, g.dec, g.pmra, g.pmdec,
       g.parallax, g.parallax_error, g.parallax_over_error, g.ruwe,
       g.phot_g_mean_mag, g.nu_eff_used_in_astrometry, g.pseudocolour, g.ecl_lat,
       g.astrometric_params_solved,
       DISTANCE(POINT(u.ra, u.dec), POINT(g.ra, g.dec)) * 3600 AS sep_arcsec
FROM tap_upload.ids AS u
JOIN gaiadr3.gaia_source AS g
  ON g.source_id BETWEEN u.lo AND u.hi
 AND 1 = CONTAINS(POINT(g.ra, g.dec), CIRCLE(u.ra, u.dec, {RADIUS_ARCSEC}/3600.0))
"""

HP_LEVEL = 12  # source_id // 2**35 is the nested HEALPix index at level 12 (~52 arcsec pixels)


def hp_ranges(ra, dec, radius_arcsec=RADIUS_ARCSEC):
    """Source_id ranges (lo, hi) of the level-12 HEALPix pixels touching each cone, one row per (star, pixel).

    Without this, the CONTAINS-only join of an uploaded list against gaia_source sat at the archive for
    over an hour (a 5-position version took 9 min); BETWEEN on source_id uses the primary-key index.
    """
    import healpy as hp

    rows = []
    for i, (a, d) in enumerate(zip(ra, dec)):
        vec = hp.ang2vec(a, d, lonlat=True)
        for pix in hp.query_disc(2**HP_LEVEL, vec, np.radians(radius_arcsec / 3600), inclusive=True, nest=True):
            rows.append((i, int(pix) << 35, ((int(pix) + 1) << 35) - 1))
    return pd.DataFrame(rows, columns=["i", "lo", "hi"])


def run() -> pd.DataFrame:
    from dr4kit import tap

    t = pd.read_csv(INPUTS / "guo2025_tablea1.csv")
    base = pd.DataFrame({"name": t["Name"].map(norm_name), "ra": t["RAJ2000"], "dec": t["DEJ2000"]})
    r = hp_ranges(base.ra.to_numpy(), base.dec.to_numpy())
    up = r.merge(base, left_on="i", right_index=True).drop(columns="i")
    return tap.query(ADQL, upload=up)


def best(cands: pd.DataFrame) -> pd.DataFrame:
    c = cands.sort_values(["name", "sep_arcsec"]).copy()
    c["n_cand"] = c.groupby("name")["name"].transform("size")
    c["dG_next"] = c.groupby("name")["phot_g_mean_mag"].transform(lambda s: s.iloc[1] - s.iloc[0] if len(s) > 1 else float("nan"))
    return c.drop_duplicates("name").reset_index(drop=True)


if __name__ == "__main__":
    cands = run()
    b = best(cands)
    b.to_parquet(RESULTS / "dr3_match_tablea1.parquet")
    print(len(cands), "candidates;", len(b), "of 1236 stars matched")
    print(b.sep_arcsec.describe().round(3).to_string())
    print(b.n_cand.value_counts().sort_index().to_string())
