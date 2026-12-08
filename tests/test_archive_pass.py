import numpy as np
import pandas as pd
import pytest

from match_dr3 import best, hp_ranges


def test_hp_ranges_cover_position():
    healpy = pytest.importorskip("healpy")
    ra, dec = np.array([90.0, 10.0]), np.array([10.0, -30.0])
    r = hp_ranges(ra, dec)
    assert set(r.i) == {0, 1}
    for i in (0, 1):
        pix = healpy.ang2pix(2**12, ra[i], dec[i], lonlat=True, nest=True)
        sid = (int(pix) << 35) + 12345  # any source in that pixel
        assert ((r.i == i) & (r.lo <= sid) & (sid <= r.hi)).any()
    assert ((r.hi - r.lo + 1) == 2**35).all()


def test_best_picks_nearest_and_counts():
    c = pd.DataFrame({"name": ["a", "a", "b"], "sep_arcsec": [1.0, 0.2, 0.5], "phot_g_mean_mag": [12.0, 15.0, 13.0],
                      "dr3_source_id": [1, 2, 3]})
    b = best(c).set_index("name")
    assert b.loc["a", "dr3_source_id"] == 2 and b.loc["a", "n_cand"] == 2
    assert b.loc["a", "dG_next"] == pytest.approx(-3.0)
    assert b.loc["b", "n_cand"] == 1 and np.isnan(b.loc["b", "dG_next"])


def test_dr3_zeropoint_known_value_and_nan():
    pytest.importorskip("zero_point")
    from fit_parallax import dr3_zeropoint

    df = pd.DataFrame({"phot_g_mean_mag": [13.0, 13.0, 13.0], "nu_eff_used_in_astrometry": [1.55, 1.55, np.nan],
                       "pseudocolour": [np.nan, np.nan, 1.5], "ecl_lat": [0.3, 0.3, 0.3],
                       "astrometric_params_solved": [31, 3, 95]})
    z = dr3_zeropoint(df)
    assert z[0] == pytest.approx(-0.0366, abs=2e-3)   # 5-parameter solution
    assert np.isnan(z[1])                              # 2-parameter solution: recipe does not apply
    assert -0.06 < z[2] < -0.01                        # 6-parameter, uses pseudocolour
