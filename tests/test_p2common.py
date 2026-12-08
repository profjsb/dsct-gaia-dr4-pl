import numpy as np
import pandas as pd

from p2common import best_match, emod_to_poe, mu_to_plx, norm_name, pick_colocated, plx_to_mu, projected_pass


def test_norm_name():
    assert norm_name("TMTS J00000295+5755393") == "TMTSJ00000295+5755393"
    assert norm_name("TMTSJ00000295+5755393") == "TMTSJ00000295+5755393"


def test_mu_plx_roundtrip():
    assert np.isclose(plx_to_mu(1.0), 10.0)  # 1 mas = 1 kpc = mu 10
    assert np.isclose(plx_to_mu(10.0), 5.0)
    p = np.array([0.3, 1.2, 7.0])
    assert np.allclose(mu_to_plx(plx_to_mu(p)), p)


def test_emod_to_poe():
    # plx/sigma = 10 -> e_mu = 2.1715/10
    assert np.isclose(emod_to_poe(5 / np.log(10) / 10), 10.0)


def test_best_match_nearest_and_counts():
    df = pd.DataFrame({"_q": [1, 1, 2], "_r": [1.5, 0.2, 0.9], "Gmag": [17.0, 12.0, 13.0], "Source": [10, 11, 20]})
    m = best_match(df)
    assert list(m.Source) == [11, 20]
    assert list(m.n_candidates) == [2, 1]
    assert np.isclose(m.dG_next.iloc[0], 5.0) and np.isnan(m.dG_next.iloc[1])


def test_projected_pass():
    plx = np.array([1.0, 1.0, 1.0, np.nan])
    e = np.array([0.08, 0.12, 0.2, 0.1])
    assert list(projected_pass(plx, e, 1.0)) == [True, False, False, False]
    assert list(projected_pass(plx, e, 0.7)) == [True, True, False, False]
    # positive bias (subtracted) lowers the corrected parallax
    assert list(projected_pass(plx, e, 0.7, bias=0.2)) == [True, False, False, False]


def test_pick_colocated_prefers_shared_row_group():
    plan = pd.DataFrame({
        "source_id": [1, 2, 3, 4, 5, 6],
        "path": ["a", "a", "a", "b", "c", "c"],
        "row_group": [0, 0, 0, 0, 1, 1],
    })
    assert pick_colocated(plan, 4) == [1, 2, 3, 5]
    assert pick_colocated(plan, 2) == [1, 2]
