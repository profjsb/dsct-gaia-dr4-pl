import numpy as np
import pandas as pd

from tablea1 import BANDS, load_tablea1


def test_load_tablea1_counts():
    d = load_tablea1()
    assert len(d.stars) == 1236
    assert len(d.obs) == 11123  # all magnitudes in the deposited table
    assert d.bands == BANDS
    assert d.stars.feh.notna().sum() == 351


def test_load_tablea1_clean():
    d = load_tablea1()
    assert (d.obs.mag_err > 0).all() and np.isfinite(d.obs.mag).all()
    assert (d.stars.ebv_err > 0).all()
    assert d.obs.star.min() == 0 and d.obs.star.max() == len(d.stars) - 1
    assert d.stars.name.str.startswith("TMTSJ").all()


def test_min_bands_reindexes(tmp_path):
    t = pd.read_csv(__import__("p2common").INPUTS / "guo2025_tablea1.csv").head(5)
    t.loc[0, [c for c in t.columns if c.endswith("mag") and not c.startswith("e_")][2:]] = np.nan
    p = tmp_path / "t.csv"
    t.to_csv(p, index=False)
    d = load_tablea1(p, min_bands=4)
    assert len(d.stars) <= 5 and d.obs.star.max() == len(d.stars) - 1
