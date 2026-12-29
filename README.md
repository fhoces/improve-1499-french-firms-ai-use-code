# Improvement of "AI Users Are Not All Alike: The Characteristics of French Firms Buying and Developing AI" (Calvino and Fontanelli)

CESifo Working Paper 11466, November 2024. A journal version appeared in Research Policy 55(5), 2026.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, from the two confidential record files the authors describe to all six columns of Table 3 (probit, average marginal
effects, survey weights, errors clustered by sampling stratum). **It holds code and no result.** The data are confidential, so the code has been
run only on made-up files, and no result was compared with the paper. **It has never run on the authors' data.**
Everything is in `improved/`. It holds none of the authors' materials and no data.

## Where to get the original materials

- **The paper**: https://econpapers.repec.org/RePEc:ces:ceswps:_11466 (CESifo Working Paper 11466). The journal version:
  https://doi.org/10.1016/j.respol.2026.105473. Its page says that the data used are confidential; it offers one supplement with tables and no code.
  No code and no data of the authors were found. Section 2 of the report lists the places searched.
- **The INSEE ICT survey of 2019** (Enquete TIC entreprises): https://doi.org/10.34724/CASD.49.3251.V1. Confidential, reached through the French
  secure data centre CASD after approval by the French statistical secrecy committee.
- **The FARE company accounts**, years 2011 to 2019: https://doi.org/10.34724/CASD.42.3654.V1. Same access.
- **The A38 industry grouping**: the paper links an OECD file that no longer opens. `improved/inputs/nace2_to_a38.tsv` is the standard NACE Rev. 2
  A*38 grouping, typed by the census project.

## Running

Python 3 with numpy, pandas and scipy (statsmodels for the tests). From `improved/`:

    python3 test/test_chain.py      # made-up files, tests and planted errors; a few minutes

The command for a holder of the data is in `improved/README.md`.
