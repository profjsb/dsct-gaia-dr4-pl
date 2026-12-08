# Multiband Period–Luminosity Relations of $\delta$ Scuti Stars with *Gaia* DR4 Parallaxes

Reproducible analysis code, committed outputs, *Gaia* query tables, LaTeX source, and machine-readable numerical provenance for *Multiband Period–Luminosity Relations of $\delta$ Scuti Stars with Gaia DR4 Parallaxes* (Joshua S. Bloom).

## Numerical Provenance

Every data number in [`paper/ms.tex`](paper/ms.tex) and the generated LaTeX tables (`paper/tab_*.tex`) is rendered via `\val{key}`, defined in [`paper/macros.tex`](paper/macros.tex) by [`paper/build_macros.py`](paper/build_macros.py). [`paper/provenance.csv`](paper/provenance.csv) traces all 3,300 keys to their exact source:

| `kind` | Source | Traceability fields |
|---|---|---|
| `csv` | Committed `results/*.csv` cell | File path, row selector, column, writer script, SHA-256 checksum, git commit |
| `json` | Committed `results/*.json` field | Same (`results/paper_sample_stats.json` also records input table SHA-256 checksums) |
| `code` | Constant in `scripts/` or `queries/` | Asserted regex match in the source file, SHA-256 checksum, git commit |
| `derived` | Arithmetic on other keys | Formula and parent keys |
| `literature` | [`paper/literature_values.csv`](paper/literature_values.csv) | Citation, table/equation locator, URL, verification status |

## Quick Verification

Using [`uv`](https://docs.astral.sh/uv/) (Python 3.11–3.13):

```bash
uv sync
uv run python paper/check_numbers.py       # verifies zero bare numerals, all macros defined, build current
uv run pytest tests/test_paper_macros.py   # checks provenance SHA-256s, cell matches, and derived values
uv run pytest                              # runs the full offline unit-test suite
```

## Rebuilding Macros, Figures, and Manuscript PDF

```bash
uv run python paper/sample_stats.py        # regenerates results/paper_sample_stats.json from cached Parquet/CSV
uv run python paper/build_macros.py        # regenerates paper/macros.tex, paper/provenance.csv, paper/tab_*.tex
uv run python paper/make_figures.py        # regenerates paper/figures/fig1..fig6
cd paper && tectonic ms.tex                # compiles paper/ms.pdf
```

All MCMC, maximum-likelihood, parallax-scatter, and metallicity scripts in [`scripts/`](scripts/) run offline against the committed inputs in [`data_inputs/guo2025_tablea1.csv`](data_inputs/guo2025_tablea1.csv) and [`results/*.parquet`](results/). Re-querying external 3D dust maps (`scripts/dust_compare.py fetch`) additionally requires local Bayestar19, SFD, and Edenhofer+2024 map files (Dataverse/Zenodo DOIs documented in `scripts/dust_compare.py`).

## Repository Layout

- `paper/` — LaTeX manuscript (`ms.tex`, `refs.bib`, `tab_*.tex`, `figures/*.pdf`), macro/table builder (`build_macros.py`), bare-numeral verifier (`check_numbers.py`), `literature_values.csv`, `macros.tex`, and `provenance.csv`
- `results/` — Committed CSV/JSON analysis outputs referenced by `provenance.csv` plus the three cached *Gaia* DR3/DR4 Parquet input tables whose SHA-256 checksums are recorded in `results/paper_sample_stats.json`
- `data_inputs/` — Public Guo et al. (2025) Table A.1 catalog (`guo2025_tablea1.csv`)
- `scripts/` — Bayesian (`PyMC`), maximum-likelihood, astrometric-scatter, metallicity, and dust-comparison analysis code
- `queries/` — ADQL queries used against the *Gaia* DR4 archive
- `tests/` — Automated verification tests for numerical provenance, models, and analysis routines

## License

Code is released under the [MIT License](LICENSE). Committed result tables and provenance metadata are provided for open scientific reuse (CC-BY 4.0).
