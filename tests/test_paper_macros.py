"""The paper's numbers: macros are current, every number in ms.tex is a macro, and macros match their sources."""

import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd

P2 = Path(__file__).resolve().parents[1]
PAPER = P2 / "paper"


def test_no_bare_numbers_and_build_is_current():
    r = subprocess.run([sys.executable, str(PAPER / "check_numbers.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_macros_match_their_source_cells():
    prov = {r["key"]: r for r in csv.DictReader((PAPER / "provenance.csv").open())}
    m0 = pd.read_csv(P2 / "results" / "m0_parallax_fits.csv")
    ks = m0[(m0.case == "DR4 bias") & (m0.band == "Ks")].iloc[0]
    assert prov["pl.dr4bias.Ks.M0"]["printed"] == f"{ks.M0:.3f}"
    assert prov["pl.dr4bias.Ks.alpha"]["printed"] == f"{ks.alpha:.3f}"
    assert prov["pl.dr4bias.Ks.M0"]["source"] == "results/m0_parallax_fits.csv"
    off = m0[(m0.case == "DR4 bias + dplx") & (m0.band == "Ks")].iloc[0]
    assert prov["pl.dr4biasdplx.dplx"]["printed"] == f"{off.dplx_uas:+.1f}"
    # every key has a source, and every file source has a checksum
    for key, r in prov.items():
        assert r["source"], key
        if r["source"] != "macros":
            assert len(r["source_sha256"]) == 64, key


def test_derived_values_recompute():
    prov = {r["key"]: r for r in csv.DictReader((PAPER / "provenance.csv").open())}
    a, b = float(prov["pl.dr4bias.Ks.M0"]["unrounded"]), float(prov["pl.dr3z5.Ks.M0"]["unrounded"])
    assert abs(float(prov["d.M0.Ks"]["unrounded"]) - (a - b)) < 1e-9
    assert prov["d.M0.Ks"]["kind"] == "derived" and "pl.dr4bias.Ks.M0" in prov["d.M0.Ks"]["selector"]
