import numpy as np
import pytest

import model


def test_ccm89_v_band_is_rv():
    a, b = model.ccm89_ab(0.55)
    assert np.isclose(a[0], 1.0, atol=0.01) and np.isclose(b[0], 0.0, atol=0.02)


def test_ccm89_k_over_v():
    # CCM89: A_K/A_V ~ 0.114 at 2.19 um for R_V = 3.1
    a, b = model.ccm89_ab(2.19)
    assert np.isclose(a[0] + b[0] / 3.1, 0.114, atol=0.002)


def test_ext_coeff_decreases_with_wavelength():
    R = model.ext_coeff(["g", "r", "i", "z", "y", "J", "H", "Ks", "W1", "W2"])
    assert np.all(np.diff(R) < 0)


def test_simulate_shapes():
    d, truth = model.simulate(n_stars=50, bands=("r", "Ks"), seed=3)
    assert set(d.obs.band) == {"r", "Ks"}
    assert d.obs.star.max() < len(d.stars)
    assert (d.stars.plx > 0).all()
    assert truth["alpha"].shape == (2,)


@pytest.mark.parametrize("mode,bias", [("mu", 0.0), ("parallax", 0.02)])
def test_recovers_table2_truth(mode, bias):
    d, truth = model.simulate(n_stars=150, bands=("r", "Ks"), seed=11, plx_bias=bias)
    idata = model.fit(model.build_model(d, mode=mode), draws=400, tune=400, chains=2, seed=5)
    s = model.summarize(idata, truth)
    assert model.max_rhat(idata) < 1.05
    assert (s.z.abs() < 4).all(), s


def test_uncorrected_bias_shifts_zero_point():
    """mu mode ignores a +20 uas parallax bias: zero points come out too faint."""
    d, truth = model.simulate(n_stars=150, bands=("r", "Ks"), seed=11, plx_bias=0.02)
    idata = model.fit(model.build_model(d, mode="mu"), draws=400, tune=400, chains=2, seed=5)
    s = model.summarize(idata, truth)
    m0 = s[s.param == "M0"]
    assert (m0["mean"] - m0["truth"] > 0.03).all(), m0
