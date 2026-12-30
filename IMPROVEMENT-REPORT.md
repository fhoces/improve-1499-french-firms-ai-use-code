# Improvement report: AI Users Are Not All Alike

| | |
|---|---|
| Study | AI Users Are Not All Alike: The Characteristics of French Firms Buying and Developing AI |
| Authors | Flavio Calvino and Luca Fontanelli, 2024 |
| Version used | CESifo Working Paper 11466, November 2024, https://econpapers.repec.org/RePEc:ces:ceswps:_11466 |
| Census score before | 2 of 6: method described in detail; no code or data published |
| Census score after | 3 of 6: code for the chain from the two record files to Table 3, written from the paper; mark "our code, never run on the authors' data" |
| Date | 28 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 6.17 dollars at API list prices: 2.73 for the searches, the code and its checks and 3.44 for the second check and this repository |

## 1. Summary
The authors published no code, and their data (the French ICT survey of 2019 matched to company accounts) are confidential.
This repository adds Python code, written from the paper, that goes from those two files to all six columns of Table 3,
with every step the paper leaves open as a named switch. It has run only on made-up files, so it reproduces no published
number; a researcher with access to the data through the French secure data centre could test Table 3 with it directly.

## 2. What the authors published
The working paper, with its tables, and a journal version (Research Policy, 2026) whose page says that the data are
confidential and offers one supplement with fuller tables and the classification of sectors, but no code. The census
searched on 22 and 23 December 2026: the publication pages, the authors' sites, GitHub, Zenodo, DataCite, Crossref and a
web search, with no materials found. Searched again on 28 December 2026: GitHub repositories by title and by the authors'
names (none) and DataCite for the study (none). The file of the OECD industry classification that the paper links
(footnote 12) no longer opens (404).

## 3. What was improved
`code/` holds the chain. It reads the ICT survey file and the panel of company accounts, keeps the Siren code as text,
and builds the variables of Section 3 of the paper: AI user, AI buyer (AI from an external provider, off the shelf or
customised) and AI developer (AI developed in house), with firms allowed to be both (footnote 11); the number of business
digital technologies (ERP, CRM, e-commerce; 0 to 3); fast broadband (100 Mbit/s or more); ICT specialists; ICT training
for staff who are not ICT specialists; log employment and log age in 2018; industry (A38) and region. It then fits the
probit of Equation 1 with the survey weights for each of the three outcomes, without and with the ICT controls, and
reports the average marginal effects with standard errors clustered by sampling stratum (Table 3).
The main output is the marginal effect of log employment with the ICT controls: printed as 0.00419 (SE 0.00175, two
stars) for AI developers (Model 6) and -0.00359 (SE 0.00409, no star) for AI buyers (Model 4), with N = 8,268.
The real column names are not public, so a small map file (`inputs/columns.tsv`) points the code at them.
`test/targets.tsv` holds 15 printed numbers of Table 3. With `--targets test/targets.tsv` the code compares each with
ours under the census match rule; they never enter a computation.
`test/make_fake.py` writes made-up files shaped like the two real files (about 9,200 firms in 50 strata, firms with 500
or more employees taken with weight 1, skip patterns and blanks, a panel of about 110,000 firm-years with missing years,
firms outside the survey and Siren codes with leading zeros). It also writes the analysis file that should result, from
its own draws.

## 4. How it was checked
All on made-up files, by the census project (`test/test_chain.py`, results in `test/results.txt`):
- The analysis file built from the raw made-up files equals the generator's own file: same 8,334 firms, largest gap 2e-15.
- The probit marginal effects and clustered standard errors equal an independent computation with statsmodels (a
  weighted probit, cluster errors, marginal effects by numerical derivative): largest gap 1e-11 in the effects, 2e-6 in
  relative terms in the standard errors.
- The linear probability switch equals statsmodels weighted least squares with clusters.
- Stata's rule for perfect prediction: an industry with no developer is dropped in Models 5 and 6 only, and the result
  then equals statsmodels without that industry.
- The command stops with a clear message when a file is missing; the target comparison passes on its own rounded output
  and fails when a target is moved by 3 percent.
- Seven planted errors are all caught: no weights; buyers defined as firms that buy and do not develop; size taken from
  2019; fast broadband from the 30 Mbit/s class; web and EDI sales counted as two technologies; clusters by industry;
  Siren codes read as numbers in the accounts.
- A run from a clean copy gives the same files.
- A second check by a new agent, on 28 December 2026. Before reading this code, it wrote its own probit with average
  marginal effects, survey weights and stratum clusters from the paper, and ran it on the same made-up files. Its numbers
  for Model 6 (0.0092095, SE 0.0015027) and Model 4 (0.0113979, SE 0.0042884) equal those of this code, on the same 8,334
  firms. It planted further errors, and all were caught: a weight taken by size class in place of the stratum's own (the
  generator's weights are close to constant within a size class, so this one moves the effect only in the fifth decimal and
  is caught by the strict tolerance and by the direct comparison of weights); weights recalibrated to stratum totals; the
  sampling rate in place of the weight; an unweighted average of the marginal effects; clusters by size class, by sector
  group, by region and by firm. A harmless rescaling of the weights changes no estimate, as it should.
- The same check found three choices that the code made but did not list. They are now listed in the choices file: a user
  of AI with no answer on its source leaves the sample of all six models; the initial year is exactly 2011 or the year of
  creation; the rule on perfect prediction does not check the omitted level of each fixed effect or the 0/1 ICT regressors
  (the probit then stops). No number moved.

## 5. What it does not do
It gives no number of the study: made-up files never do. It has never run on the authors' data. It does not rebuild
Table 4 (productivity), the biprobit of Table A.1 or the endogenous treatment models, though the sample rule already
requires the productivity inputs of Table 4. It does not explain why Table 3 uses 8,268 of about 9,000 firms; it offers
one reading (below) and reports the firms lost at each step.

## 6. Choices the paper does not state
The open steps are switches in `code/settings.tsv`, written down before any run, or fixed choices; `out/choices.tsv` lists all with their place in
the paper.
- Sample: the default keeps a firm only if it also has positive value added and employment in 2019 and in its initial
  year, because Tables 3 and 4 print the same N; the alternative keeps every firm with the Equation 1 variables.
- Size and age are measured in 2018; age is 2018 minus the year of creation, and a firm created in 2018 has no log age
  and leaves the sample (alternative: log of age plus one).
- Fast broadband: firms without fixed broadband count as 0. E-commerce: sales through the web or by EDI, counted once.
- Marginal effects of 0/1 regressors: derivative, as Stata's margins does without factor notation (alternative: discrete
  change). The headline regressor is continuous, so this does not touch the main number.
- Model: probit, as in Equation 1 (alternative: a weighted linear probability model).
- Industry groups: the paper names the OECD STAN A38 classification for the fixed effects (footnote 12). The code uses the
  standard NACE Rev. 2 A*38 grouping, which has the same 38 groups at two digits, since the OECD file the paper links is
  gone. The paper's own table of sectors (Table A.2, ten macro-sectors) serves the shares of Figure 1, not the fixed
  effects. The journal supplement, which also gives a classification of sectors, was not read.
- Why one sample for Tables 3 and 4: an earlier version of the paper (LEM Working Paper 2023/35, a logit) printed 8,588
  firms for the adoption models and 8,392 for the productivity models. The version used here prints 8,268 for both, fewer
  than either. This fits the reading that the productivity inputs now also bind Table 3, but the paper does not say so.
- A user of AI with no answer on the source of its AI leaves the sample, so that all six models share one sample.
- Perfect prediction: Stata's rule is applied to the fixed-effect dummies; the omitted level and the 0/1 ICT regressors are
  not checked, and the probit then stops. With one N printed for all six models, no such drop should occur in the real data.

## 7. How to get the data
Both inputs are confidential and are reached only through the French secure data centre CASD, after approval by the
French statistical secrecy committee: the INSEE ICT survey of 2019 (https://doi.org/10.34724/CASD.49.3251.V1) and the
FARE company accounts (https://doi.org/10.34724/CASD.42.3654.V1), years 2011 to 2019. Nothing was obtained. The repository
holds no data.

## 8. How to run it
Python 3.11 with numpy, pandas, scipy (statsmodels for the tests only). From the folder `improved/`:
- Tests: `python3 test/test_chain.py`
- Made-up files and a run: `python3 test/make_fake.py fake` then `python3 code/run_all.py fake --out out`
- Real data: put the two files, `columns.tsv` with the real column names and `nace2_to_a38.tsv` in one folder, then
  `python3 code/run_all.py <folder> --targets test/targets.tsv`. Exit code 0 when every check passed, 1 when one failed,
  2 when an input stopped the run.

## 9. Files
- `code/`: `chain.py` (the chain), `run_all.py` (one command), `settings.tsv` (the switches).
- `inputs/`: `columns.tsv`, `nace2_to_a38.tsv`, `SOURCES.tsv`, `README.txt`.
- `test/`: `make_fake.py`, `test_chain.py`, `targets.tsv` (printed numbers of Table 3), `results.txt`.
- The note written before any run, and the working log, are kept by the census project and are not in this repository.
- `out/`: the outputs of one run on made-up files (`table3.tsv`, `sample.txt`, `checks.txt`, `choices.tsv`, `main.txt`).
  They are not numbers of the study. `README.txt` says so.
