"""One command for the whole chain: ICT survey 2019 + balance sheets 2011-2019 -> Table 3 (all six models).

    python3 code/run_all.py <inputs folder> [--out <folder>] [--set switch=value ...] [--targets <file>]

<inputs folder> holds columns.tsv (the real column names and answer codes), nace2_to_a38.tsv and the two data files that
columns.tsv names. The real files are confidential (CASD); see the README. With --targets test/targets.tsv the paper's printed
numbers are compared with ours in checks.txt; they never enter a computation.
Exit code: 0 when every check passed, 1 when a check failed, 2 when an input stopped the run.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain  # noqa: E402

FIXED = [  # choices that are not switches but are still ours
    ("buyer and developer", "buyer = AI user whose AI came from an external provider (off the shelf or customised); developer = "
     "AI user whose AI was developed in house; a firm can be both; non-users are 0 on both", "page 7; footnote 11"),
    ("blank answers", "a blank answer to a question asked of everyone is missing, and the firm leaves the sample", "not stated"),
    ("blank source of AI", "for an AI user, buyer is missing when neither external item is yes and one is blank, developer is missing "
     "when the in-house item is blank; such a firm leaves the sample of all six models (one sample for all models)",
     "not stated; Table 3 prints one N for all six models"),
    ("initial year", "the initial year is 2011, or the year of creation when later; a firm with no accounts in that exact year "
     "leaves the common sample (no later year stands in)", "Equation 2 and footnotes 13 and 14 (words of the paper)"),
    ("industry", "A38 code from the 2-digit NACE code, through the standard NACE Rev. 2 A*38 grouping in nace2_to_a38.tsv "
     "(the same 38 groups as OECD STAN A38 on ISIC Rev. 4 at two digits); the ten macro-sectors of Table A.2 serve the "
     "shares of Figure 1, not the fixed effects", "footnote 12 (its link is dead); Table A.2"),
    ("region", "region code of the survey file", "footnote 12"),
    ("base levels", "first industry and first region in sort order are the omitted levels (does not change any marginal effect)",
     "not stated"),
    ("perfect prediction", "Stata's rule: a fixed-effect dummy that predicts the outcome perfectly is dropped with its "
     "observations; N reported per model. Not checked: the omitted (base) level of each fixed effect and the 0/1 ICT "
     "regressors; if one of them predicts perfectly the probit stops with 'did not converge' (Stata's handling of that "
     "case was not verified)", "Table 3 prints N = 8,268 in all six models"),
    ("AME variance", "delta method, covariates held fixed, clustered variance of the probit with G/(G-1)", "Table 3 note"),
    ("stars", "two-sided normal p-values: *** < 0.01, ** < 0.05, * < 0.1", "Table 3 note"),
]


def match(ours, printed, digits_rule=True):
    """The match rule of the frozen note: within 4 percent and same sign, and it rounds to the printed digits."""
    p = float(printed)
    dec = len(printed.split(".")[1]) if "." in printed else 0
    band = abs(ours - p) <= 0.04 * abs(p) and np.sign(ours) == np.sign(p)
    rounds = round(ours, dec) == round(p, dec)
    return band and (rounds or not digits_rule)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--targets", default=None)
    args = ap.parse_args(argv)
    out = args.out or os.path.join(os.path.dirname(HERE), "out")
    os.makedirs(out, exist_ok=True)
    try:
        sw, st = chain.read_settings(os.path.join(HERE, "settings.tsv"), args.set)
        sv, bs, a38, cols = chain.load(args.inputs)
        a, steps = chain.build_analysis(sv, bs, a38, cols, sw)
    except chain.InputStop as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 2
    tab, info = chain.table3(a, sw)

    a.to_csv(os.path.join(out, "analysis.csv"), index=False)
    tab.to_csv(os.path.join(out, "table3.tsv"), sep="\t", index=False, float_format="%.8g")
    with open(os.path.join(out, "sample.txt"), "w") as f:
        for name, n in steps:
            f.write(f"{n}\t{name}\n")
    ch = []
    for _, r in st.iterrows():
        ch.append((r["switch"], sw[r["switch"]], "default" if sw[r["switch"]] == r["default"] else "changed",
                   r["place in the paper"]))
    for name, val, place in FIXED:
        ch.append((name, val, "fixed", place))
    pd.DataFrame(ch, columns=["choice", "value", "status", "place in the paper"]).to_csv(
        os.path.join(out, "choices.tsv"), sep="\t", index=False)

    checks = []
    ns = {m: info[m]["n"] for m in info}
    checks.append(("same N in all six models (Table 3 prints one N)", str(sorted(set(ns.values()))), "one value",
                   len(set(ns.values())) == 1))
    drops = {m: info[m]["dropped"] for m in info if info[m]["dropped"]}
    checks.append(("no fixed-effect dummy dropped for perfect prediction", str(drops) if drops else "none", "none",
                   not drops))
    shares = {o: float(np.average(a[o], weights=a.w)) for o in chain.OUTCOMES}
    checks.append(("weighted shares of users, buyers, developers in the sample",
                   " ".join(f"{shares[o]:.4f}" for o in chain.OUTCOMES), "buyers + developers >= users",
                   shares["ai_buyer"] + shares["ai_developer"] >= shares["ai_user"] - 1e-12))
    if args.targets:
        tg = pd.read_csv(args.targets, sep="\t", dtype=str)
        for _, t in tg.iterrows():
            if t.what == "n":
                ours = info[int(t.model)]["n"]
                checks.append((f"N, Model {t.model} ({t.place})", str(ours), t.value, ours == int(t.value.replace(",", ""))))
                continue
            r = tab[(tab.model == int(t.model)) & (tab.term == t.term)].iloc[0]
            if t.what == "ame":
                checks.append((f"AME of {t.term}, Model {t.model} ({t.place})", f"{r.ame:.6g}", t.value, match(r.ame, t.value)))
            elif t.what == "se":
                checks.append((f"SE of {t.term}, Model {t.model} ({t.place})", f"{r.se:.6g}", t.value, match(r.se, t.value)))
            elif t.what == "stars":
                v = "" if t.value == "none" else t.value
                checks.append((f"stars of {t.term}, Model {t.model} ({t.place})", r.stars or "none", t.value, r.stars == v))
            elif t.what == "fit":
                checks.append((f"pseudo R2, Model {t.model} ({t.place})", f"{r.fit:.4g}", t.value, match(r.fit, t.value)))
    with open(os.path.join(out, "checks.txt"), "w") as f:
        for name, ours, target, ok in checks:
            f.write(f"{'PASSED' if ok else 'FAILED'}\t{name}\tours {ours}\ttarget {target}\n")
    m6 = tab[(tab.model == 6) & (tab.term == "log_emp")].iloc[0]
    m4 = tab[(tab.model == 4) & (tab.term == "log_emp")].iloc[0]
    with open(os.path.join(out, "main.txt"), "w") as f:
        f.write("Table 3, average marginal effect of log employment with the ICT controls\n")
        f.write(f"Model 6 (AI developer): {m6.ame:.5f} ({m6.se:.5f}) {m6.stars}  N = {m6.n}\n")
        f.write(f"Model 4 (AI buyer):     {m4.ame:.5f} ({m4.se:.5f}) {m4.stars}  N = {m4.n}\n")
        f.write("Inputs: " + ("the files in " + os.path.basename(os.path.abspath(args.inputs))) + "\n")
    print(open(os.path.join(out, "main.txt")).read(), end="")
    print(open(os.path.join(out, "checks.txt")).read(), end="")
    return 0 if all(c[3] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
