"""Tests of the chain on made-up files only. None of these numbers is a number of the study.

    python3 test/test_chain.py [<work folder>]

T1 the analysis file built from the raw made-up files equals the generator's truth file.
T2 our probit AMEs and clustered SEs equal an independent route on the truth file (statsmodels GLM probit, weights,
   clusters; AMEs by a numerical derivative; delta method by a numerical Jacobian).
T3 the linear-probability switch equals statsmodels WLS with clusters on the truth file.
T4 Stata's rule on perfect prediction: an industry with no developer is dropped in Models 5 and 6 only.
T5 run_all.py: exit 0 on good files, exit 2 when a file is missing; the target comparison passes on its own rounded output and
   fails on a perturbed target.
Planted errors (a) to (g) of the frozen note: each must make T1, T2 or the run fail.
Writes test/results.txt. Exit 0 when every test passed and every planted error was caught.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)
import chain  # noqa: E402
import make_fake  # noqa: E402

# statsmodels warns that cluster errors are "not fully supported with var_weights"; T2 compares them with our own
# analytic sandwich, which is the point of the test.
warnings.filterwarnings("ignore", message="cov_type not fully supported")

VARS = chain.OUTCOMES + chain.REGRESSORS + ["industry", "region", "stratum", "w"]


def build(folder, overrides=()):
    sw, _ = chain.read_settings(os.path.join(ROOT, "code", "settings.tsv"), overrides)
    sv, bs, a38, cols = chain.load(folder)
    a, _ = chain.build_analysis(sv, bs, a38, cols, sw)
    return a, sw


def t1(a, truth):
    """Same firms and the same value of every variable."""
    if len(a) != len(truth) or set(a.siren) != set(truth.siren):
        return False, f"firms: ours {len(a)}, truth {len(truth)}"
    x = a.set_index("siren").loc[truth.siren]
    t = truth.set_index("siren")
    worst = 0.0
    for v in VARS:
        if v in ("industry", "region", "stratum"):
            if not (x[v].astype(str).to_numpy() == t[v].astype(str).to_numpy()).all():
                return False, f"{v} differs"
        else:
            worst = max(worst, float(np.max(np.abs(x[v].astype(float).to_numpy() - t[v].astype(float).to_numpy()))))
    return worst < 1e-9, f"{len(a)} firms, largest difference {worst:.2e}"


def independent(truth, outcome, controls, model="probit"):
    """statsmodels on the truth file: estimates, AME of every named regressor and its SE."""
    names = ["log_emp", "log_age"] + (chain.REGRESSORS[2:] if controls else [])
    X = truth[names].astype(float)
    X = pd.concat([X, pd.get_dummies(truth.industry, prefix="i", drop_first=True, dtype=float),
                   pd.get_dummies(truth.region.astype(str), prefix="r", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X)
    y = truth[outcome].astype(float).to_numpy()
    w = truth.w.astype(float).to_numpy()
    g = pd.factorize(truth.stratum)[0]
    G = len(set(g))
    if model == "lpm":
        r = sm.WLS(y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": g, "use_correction": True})
        return {nm: (r.params[nm], r.bse[nm]) for nm in names}
    r = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.Probit()), var_weights=w).fit(
        tol=1e-12, cov_type="cluster", cov_kwds={"groups": g, "use_correction": False})
    V = r.cov_params().to_numpy() * G / (G - 1)
    b = r.params.to_numpy()
    Xa = X.to_numpy()
    sw_ = w / w.sum()

    def ame(bb, j, h=1e-5):
        x1, x0 = Xa.copy(), Xa.copy()
        x1[:, j] += h
        x0[:, j] -= h
        return np.sum(sw_ * (norm.cdf(x1 @ bb) - norm.cdf(x0 @ bb))) / (2 * h)
    out = {}
    for nm in names:
        j = list(X.columns).index(nm)
        a0 = ame(b, j)
        J = np.zeros(len(b))
        for k in range(len(b)):
            e = np.zeros(len(b)); e[k] = 1e-6
            J[k] = (ame(b + e, j) - ame(b - e, j)) / 2e-6
        out[nm] = (a0, float(np.sqrt(J @ V @ J)))
    return out


def t2(a, sw, truth, model="probit"):
    worst_b, worst_s = 0.0, 0.0
    for m, outcome, controls in chain.MODELS:
        ours = chain.estimate(a, outcome, controls, sw)
        ind = independent(truth, outcome, controls, model)
        for nm, (b, s) in ind.items():
            worst_b = max(worst_b, abs(ours["ame"][nm] - b))
            worst_s = max(worst_s, abs(ours["se"][nm] / s - 1))
    ok = worst_b < 5e-6 and worst_s < 1e-3
    return ok, f"largest AME gap {worst_b:.2e}, largest relative SE gap {worst_s:.2e}"


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="t1499-")
    fake = os.path.join(work, "fake")
    make_fake.make(fake)
    truth = pd.read_csv(os.path.join(fake, "truth.csv"), dtype={"siren": str, "region": str, "stratum": str})
    res = []

    a, sw = build(fake)
    res.append(("T1 analysis file equals truth", *t1(a, truth)))
    res.append(("T2 probit AMEs and SEs equal statsmodels on truth", *t2(a, sw, truth)))
    a_l, sw_l = build(fake, ["model=lpm"])
    res.append(("T3 linear probability switch equals statsmodels WLS on truth", *t2(a_l, sw_l, truth, "lpm")))

    thin = os.path.join(work, "thin")
    make_fake.make(thin, thin_cell=True)
    a_t, sw_t = build(thin)
    tab, info = chain.table3(a_t, sw_t)
    ns = [info[m]["n"] for m in range(1, 7)]
    cb = int((a_t.industry == "CB").sum())
    tt = pd.read_csv(os.path.join(thin, "truth.csv"), dtype={"siren": str, "region": str, "stratum": str})
    ok4 = (ns[0] == ns[1] == ns[2] == ns[3] == len(a_t) and ns[4] == ns[5] == len(a_t) - cb
           and info[6]["dropped"] == ["industry_CB"])
    # and the estimate on the reduced sample equals statsmodels on the truth file without CB
    t_red = tt[tt.industry != "CB"]
    ind = independent(t_red, "ai_developer", True)
    gap = abs(info[6]["ame"]["log_emp"] - ind["log_emp"][0])
    res.append(("T4 perfect prediction: CB dropped in Models 5-6 only, estimate equals statsmodels without CB",
                ok4 and gap < 5e-6, f"N by model {ns}, CB firms {cb}, dropped {info[6]['dropped']}, AME gap {gap:.1e}"))

    py = sys.executable
    o = os.path.join(work, "out")
    r = subprocess.run([py, os.path.join(ROOT, "code", "run_all.py"), fake, "--out", o], capture_output=True, text=True)
    empty = os.path.join(work, "empty")
    os.makedirs(empty, exist_ok=True)
    shutil.copy(os.path.join(fake, "columns.tsv"), empty)
    r2 = subprocess.run([py, os.path.join(ROOT, "code", "run_all.py"), empty, "--out", os.path.join(work, "o2")],
                        capture_output=True, text=True)
    tb = pd.read_csv(os.path.join(o, "table3.tsv"), sep="\t")
    row = tb[(tb.model == 6) & (tb.term == "log_emp")].iloc[0]
    tg = os.path.join(work, "tg.tsv")
    pd.DataFrame([{"model": 6, "term": "log_emp", "what": "ame", "value": f"{row.ame:.5f}", "place": "own output"},
                  {"model": 6, "term": "log_emp", "what": "se", "value": f"{row.se:.5f}", "place": "own output"},
                  {"model": 6, "term": "", "what": "n", "value": str(int(row.n)), "place": "own output"}]).to_csv(tg, sep="\t", index=False)
    r3 = subprocess.run([py, os.path.join(ROOT, "code", "run_all.py"), fake, "--out", os.path.join(work, "o3"), "--targets", tg],
                        capture_output=True, text=True)
    tg2 = os.path.join(work, "tg2.tsv")
    pd.DataFrame([{"model": 6, "term": "log_emp", "what": "ame", "value": f"{row.ame * 1.03:.5f}", "place": "perturbed 3%"}]
                 ).to_csv(tg2, sep="\t", index=False)
    r4 = subprocess.run([py, os.path.join(ROOT, "code", "run_all.py"), fake, "--out", os.path.join(work, "o4"), "--targets", tg2],
                        capture_output=True, text=True)
    res.append(("T5 run_all: 0 on good files, 2 on a missing file, targets pass on own rounding, fail when 3% off",
                (r.returncode, r2.returncode, r3.returncode, r4.returncode) == (0, 2, 0, 1),
                f"exit codes {r.returncode}, {r2.returncode}, {r3.returncode}, {r4.returncode}"))

    # ---------------- planted errors: each must be caught
    caught = []

    def planted(label, fn):
        try:
            aa, ss = fn()
        except chain.InputStop as e:
            caught.append((label, True, f"run stopped: {e}"))
            return
        ok1, d1 = t1(aa, truth)
        ok2, d2 = t2(aa, ss, truth)
        caught.append((label, not (ok1 and ok2), f"T1 {'passed' if ok1 else 'FAILED'} ({d1}); T2 {'passed' if ok2 else 'FAILED'} ({d2})"))

    planted("(a) no weights", lambda: build(fake, ["weights=none"]))
    orig_sv = chain.survey_vars

    def exclusive(*args):
        out = orig_sv(*args)
        out.loc[out.ai_developer == 1, "ai_buyer"] = 0.0
        return out
    chain.survey_vars = exclusive
    planted("(b) buyer = external and not in house", lambda: build(fake))
    chain.survey_vars = orig_sv
    planted("(c) size from 2019 instead of 2018", lambda: build(fake, ["year_size=2019"]))
    planted("(d) fast broadband from the 30 Mbit/s class", lambda: build(fake, ["fast_broadband=from_30"]))

    def twice(*args):
        out = orig_sv(*args)
        sv, a38, cols, sw = args
        web = chain.yesno(sv[cols[("survey", "esale_web")]], cols)
        edi = chain.yesno(sv[cols[("survey", "esale_edi")]], cols)
        out["n_digital"] = (chain.yesno(sv[cols[("survey", "erp")]], cols) + chain.yesno(sv[cols[("survey", "crm")]], cols)
                            + web + edi.fillna(0))
        return out
    chain.survey_vars = twice
    planted("(e) web and EDI counted as two technologies", lambda: build(fake))
    chain.survey_vars = orig_sv

    def by_industry():
        aa, ss = build(fake)
        aa = aa.copy()
        aa["stratum"] = aa["industry"]
        return aa, ss
    planted("(f) clusters by industry instead of stratum", by_industry)
    orig_load = chain.load

    def numeric_siren(folder):
        sv, bs, a38, cols = orig_load(folder)
        c = cols[("balance", "siren")]
        bs[c] = bs[c].astype(int).astype(str)
        return sv, bs, a38, cols
    chain.load = numeric_siren
    planted("(g) Siren read as a number in the balance sheets", lambda: build(fake))
    chain.load = orig_load

    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("Tests on made-up files (test/make_fake.py, seed 1499). No number here is a number of the study.\n")
        for name, ok, detail in res:
            f.write(f"{'PASSED' if ok else 'FAILED'}\t{name}\t{detail}\n")
        for name, ok, detail in caught:
            f.write(f"{'CAUGHT' if ok else 'NOT CAUGHT'}\tplanted {name}\t{detail}\n")
    print(open(os.path.join(HERE, "results.txt")).read())
    return 0 if all(r[1] for r in res) and all(c[1] for c in caught) else 1


if __name__ == "__main__":
    sys.exit(main())
