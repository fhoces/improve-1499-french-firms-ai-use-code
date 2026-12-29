What goes in an inputs folder for code/run_all.py

1. columns.tsv: for each role (Siren code, stratum, weight, each survey question, each balance-sheet item), the name of the
   column in the real file; the answer codes for yes and no; the code of the top broadband speed class; the two file names.
2. nace2_to_a38.tsv: the NACE Rev. 2 two-digit code and its A38 group (standard grouping, typed here).
3. The ICT survey file of 2019 and the balance-sheet panel 2011 to 2019, as CSV. Both are confidential and are reached
   only through CASD after approval by the French statistical secrecy committee. This folder holds neither.
The made-up files of test/make_fake.py use the names in this columns.tsv; they are not the real names, which are not public.
