# Code for Table 3, written from the paper

The study is "AI Users Are Not All Alike: The Characteristics of French Firms Buying and Developing AI" (Calvino and Fontanelli, CESifo Working
Paper 11466, 2024). The code goes from the INSEE ICT survey of 2019 and the FARE company accounts of 2011 to 2019 to the six probit models of
Table 3, with average marginal effects. **It has never been run on the authors' data. It has no result.** What was done and checked:
[the report](../IMPROVEMENT-REPORT.md).

## The chain
1. `code/chain.py`: reads both files with the Siren code as text, builds the variables of Section 3 (AI user, buyer, developer; number of
   digital technologies; fast broadband; ICT specialists and training; log employment and log age in 2018; A38 industry; region), keeps the
   sample, fits the weighted probit, and computes the average marginal effects with errors clustered by sampling stratum. Each sample step is counted.
2. `code/run_all.py`: one command; writes `table3.tsv`, `sample.txt`, `choices.tsv`, `checks.txt` and `main.txt`.

`code/settings.tsv` holds every switch; `out/choices.tsv` gives each choice its place in the paper. `inputs/columns.tsv` maps each role to a column
name and answer code: the real names are not public, so a holder of the data sets them there.

## How to run it on the real files

    python3 code/run_all.py <folder> --out <output folder> --targets test/targets.tsv

The folder holds the two files, `columns.tsv` with the real names and `nace2_to_a38.tsv`. `--set switch=value` changes a switch.

## The tests, on made-up files

    python3 test/test_chain.py

The made-up files are written into a temporary folder. Their firms and answers are invented and say nothing about the study.
