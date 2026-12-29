"""Made-up files shaped like the 2019 ICT survey and the 2011-2019 balance sheets, as the paper describes them.

    python3 test/make_fake.py <folder> [--seed N] [--thin-cell]

Writes tic2019.csv, fare_2011_2019.csv, columns.tsv and nace2_to_a38.tsv (copied from inputs/), and truth.csv: the analysis
variables of every firm that should enter Table 3 under the frozen rules, computed from the generator's own draws, never from
the raw columns. None of these numbers is a number of the study. Shares are set near the paper's (users about 11 percent,
buyers about 10, developers about 3; page 9), and the survey takes every firm with 500+ employees (page 7).
--thin-cell makes one industry with no developer at all, to test Stata's rule on perfect prediction.
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(os.path.dirname(HERE), "inputs")

GROUPS = {  # sector group of the strata: (share of firms, A38 codes in it)
    "manufacturing": (0.19, ["CA", "CB", "CC", "CE", "CG", "CH", "CI", "CJ", "CK", "CL", "CM"]),
    "utilities": (0.03, ["D", "E"]), "construction": (0.12, ["F"]), "trade": (0.25, ["G"]),
    "transport": (0.07, ["H"]), "accommodation": (0.08, ["I"]), "infocom": (0.06, ["JA", "JB", "JC"]),
    "professional": (0.10, ["MA", "MB", "MC"]), "realestate": (0.03, ["L"]), "administrative": (0.07, ["N"]),
}
CLASSES = [  # frame size class: (lower, upper, share of the population, sampling rate)
    (10, 19, 0.50, 0.03), (20, 49, 0.31, 0.045), (50, 249, 0.16, 0.09), (250, 499, 0.02, 0.40), (500, None, 0.01, 1.0)]
REGIONS = {"11": .22, "24": .04, "27": .05, "28": .05, "32": .08, "44": .08, "52": .06, "53": .05, "75": .09,
           "76": .09, "84": .13, "93": .09, "94": .01, "04": .03, "01": .03}
NPOP = 150000


def make(folder, seed=1499, thin_cell=False):
    rng = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)
    a38map = pd.read_csv(os.path.join(INPUTS, "nace2_to_a38.tsv"), sep="\t", dtype=str)
    nace_of = a38map.groupby("a38").nace2.apply(list).to_dict()

    rows = []
    for g, (gshare, a38s) in GROUPS.items():
        for ci, (lo, hi, cshare, rate) in enumerate(CLASSES):
            N_h = int(round(NPOP * gshare * cshare))
            n_h = N_h if rate == 1.0 else max(3, int(round(N_h * rate)))
            for _ in range(n_h):
                rows.append((g, ci, N_h / n_h))
    f = pd.DataFrame(rows, columns=["group", "cls", "w"])
    n = len(f)
    f["stratum"] = [f"{g[:4].upper()}{c + 1}" for g, c in zip(f.group, f.cls)]
    f["a38"] = [rng.choice(GROUPS[g][1]) for g in f.group]
    f["nace2"] = [rng.choice(nace_of[a]) for a in f.a38]
    f["region"] = rng.choice(list(REGIONS), size=n, p=np.array(list(REGIONS.values())) / sum(REGIONS.values()))
    # employment in 2018 near the frame class (the frame is older than the accounts)
    lo = np.array([CLASSES[c][0] for c in f.cls], float)
    hi = np.array([CLASSES[c][1] or 0 for c in f.cls], float)
    base = np.where(f.cls == 4, 500 * (1 + rng.pareto(1.3, n)), np.exp(rng.uniform(np.log(lo), np.log(np.maximum(hi, lo) + 1))))
    emp = np.maximum(1, np.round(base * np.exp(rng.normal(0, 0.15, n))))
    emp[rng.random(n) < 0.004] = 0  # zero employment in the accounts
    f["emp18"] = np.minimum(emp, 60000)
    age = np.minimum(100, np.round(rng.gamma(2.0, 12.0, n)))
    age[rng.random(n) < 0.004] = 0  # created in 2018
    f["created"] = 2018 - age
    lemp = np.log(np.maximum(f.emp18, 1))
    lage = np.log(np.maximum(age, 1))

    def draw(z):
        return (rng.random(n) < norm.cdf(z)).astype(int)
    f["erp"] = draw(-0.6 + 0.35 * (lemp - 3))
    f["crm"] = draw(-0.5 + 0.25 * (lemp - 3) + 0.4 * (f.group == "infocom"))
    f["web"] = draw(-1.0 + 0.1 * (lemp - 3) + 0.6 * (f.group == "trade"))
    f["edi"] = draw(-1.2 + 0.3 * (lemp - 3))
    f["fixed"] = draw(1.9 + 0.2 * (lemp - 3))
    sp = np.clip(np.round(2.6 + 0.35 * (lemp - 3) + rng.normal(0, 1.1, n)), 1, 5).astype(int)
    f["speed"] = np.where(f.fixed == 1, sp, 0)
    f["spec"] = draw(-1.1 + 0.45 * (lemp - 3) + 0.8 * (f.group == "infocom"))
    f["train"] = draw(-0.9 + 0.3 * (lemp - 3))
    nd = f.erp + f.crm + ((f.web + f.edi) > 0)
    fast = ((f.fixed == 1) & (f.speed == 5)).astype(int)
    e = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], n)
    dev = (-2.38 + 0.12 * (lemp - 3) - 0.2 * (lage - 3) + 0.45 * f.spec + 0.15 * nd + 0.2 * fast
           + 0.9 * (f.group == "infocom") + e[:, 0]) > 0
    buy = (-1.50 + 0.03 * (lemp - 3) + 0.25 * f.train + 0.15 * nd + 0.15 * fast + 0.05 * f.spec + e[:, 1]) > 0
    if thin_cell:
        dev = dev & (f.a38 != "CB")
    f["dev"], f["buy"] = dev.astype(int), buy.astype(int)
    f["user"] = ((f.dev + f.buy) > 0).astype(int)

    # ---- raw survey answers: 1 = yes, 2 = no, blank = not asked or not answered
    yn = lambda x: np.where(x == 1, "1", "2").astype(object)
    s = pd.DataFrame({"siren": "", "strate": f.stratum, "poids": np.round(f.w, 6).astype(str),
                      "ape_nace2": f.nace2, "reg": f.region,
                      "tranche_eff": [["10-19", "20-49", "50-249", "250-499", "500+"][c] for c in f.cls]})
    s["ia_utilise"] = yn(f.user)
    off = np.where(f.buy == 1, np.where(rng.random(n) < 0.6, 1, 0), 0)
    cus = np.where(f.buy == 1, np.where(off == 1, (rng.random(n) < 0.3).astype(int), 1), 0)
    s["ia_dev_interne"] = np.where(f.user == 1, yn(f.dev), None)
    s["ia_ext_standard"] = np.where(f.user == 1, yn(off), None)
    s["ia_ext_adapte"] = np.where(f.user == 1, yn(cus), None)
    s["robot"] = yn(draw(-1.5 + 0.3 * (lemp - 3)))
    s["impr3d"] = yn(draw(-1.9 + 0.2 * (lemp - 3)))
    s["erp"], s["crm"] = yn(f.erp), yn(f.crm)
    s["vente_web"], s["vente_edi"] = yn(f.web), yn(f.edi)
    s["cloud"] = yn(draw(-0.3 + 0.2 * (lemp - 3)))
    s["haut_debit_fixe"] = yn(f.fixed)
    s["debit_classe"] = np.where(f.fixed == 1, f.speed.astype(str), None)
    s["specialistes_tic"] = yn(f.spec)
    s["formation_tic_non_spec"] = yn(f.train)

    missing = np.zeros(n, bool)
    def blank(col, mask):
        s.loc[mask, col] = None
    m = rng.random(n) < 0.004; blank("formation_tic_non_spec", m); missing |= m
    m = rng.random(n) < 0.003; blank("erp", m); missing |= m
    m = rng.random(n) < 0.002; blank("ia_utilise", m); blank("ia_dev_interne", m); blank("ia_ext_standard", m)
    blank("ia_ext_adapte", m); missing |= m
    m = (f.user == 1).to_numpy() & (rng.random(n) < 0.02) & ~m
    blank("ia_dev_interne", m); blank("ia_ext_standard", m); blank("ia_ext_adapte", m); missing |= m
    m = (f.fixed == 1).to_numpy() & (rng.random(n) < 0.004); blank("debit_classe", m); missing |= m
    # blanks that must NOT drop a firm: one external item yes, the other blank; web yes, EDI blank
    m = (off == 1) & (rng.random(n) < 0.05); blank("ia_ext_adapte", m)
    m = (f.web == 1).to_numpy() & (rng.random(n) < 0.03); blank("vente_edi", m)
    # blanks in columns Table 3 does not use
    blank("robot", rng.random(n) < 0.01); blank("cloud", rng.random(n) < 0.01)

    # ---- Siren codes: unique 9-digit text, some with leading zeros
    codes = np.unique(rng.integers(1_000_000, 999_999_999, size=2 * (n + 4000)))  # about 10 percent below 100,000,000
    rng.shuffle(codes)
    codes = codes[: n + 4000]
    sir = np.array([f"{c:09d}" for c in codes])
    f["siren"] = sir[:n]
    s["siren"] = f.siren
    other = sir[n:n + 4000]

    # ---- balance-sheet panel
    unmatched = rng.random(n) < 0.035
    no19 = (rng.random(n) < 0.02) & ~unmatched
    noinit = (rng.random(n) < 0.01) & ~unmatched & ~no19
    negva19 = (rng.random(n) < 0.008) & ~unmatched & ~no19 & ~noinit
    prodpw = np.exp(rng.normal(10.9, 0.5, n))
    recs = []
    for i in np.where(~unmatched)[0]:
        c0 = int(f.created[i]); y0 = max(2011, c0)
        drift = rng.normal(0.02, 0.05)
        for y in range(y0, 2020):
            if y == 2019 and no19[i]:
                continue
            if y == y0 and noinit[i] and y0 != 2018:
                continue
            e_y = f.emp18[i] if y == 2018 else max(1.0, round(f.emp18[i] * np.exp(drift * (y - 2018) + rng.normal(0, 0.12))))
            if f.emp18[i] == 0 and y != 2018:
                e_y = max(1.0, e_y)
            va = round(max(e_y, 1) * prodpw[i] * np.exp(rng.normal(0, 0.1)), 0)
            if y == 2019 and negva19[i]:
                va = -abs(va)
            recs.append((f.siren[i], y, e_y, va, round(va * 3.1, 0), c0))
    for sid in other:
        c0 = int(2018 - min(100, round(rng.gamma(2.0, 12.0))))
        e18 = max(1.0, round(np.exp(rng.normal(2.5, 1.0))))
        for y in range(max(2011, c0), 2020):
            ey = max(1.0, round(e18 * np.exp(rng.normal(0, 0.1))))
            va = round(ey * np.exp(rng.normal(10.8, 0.5)), 0)
            recs.append((sid, y, ey, va, round(va * 2.9, 0), c0))
    p = pd.DataFrame(recs, columns=["siren", "annee", "effectif", "va_reelle", "ca_reel", "annee_creation"])
    p = p.sort_values(["siren", "annee"])
    p["effectif"] = p.effectif.astype(int)
    p["va_reelle"] = p.va_reelle.astype(int)
    p["ca_reel"] = p.ca_reel.astype(int)

    s.sort_values(["strate", "siren"]).to_csv(os.path.join(folder, "tic2019.csv"), index=False)
    p.to_csv(os.path.join(folder, "fare_2011_2019.csv"), index=False)
    shutil.copy(os.path.join(INPUTS, "columns.tsv"), folder)
    shutil.copy(os.path.join(INPUTS, "nace2_to_a38.tsv"), folder)

    # ---- truth: who enters Table 3 under the frozen rules, and with which values (from the draws above)
    init_ok = ~noinit | (np.maximum(2011, f.created) == 2018)
    enter = (~unmatched) & (f.emp18 > 0) & (2018 - f.created > 0) & ~missing & ~no19 & ~negva19 & init_ok
    t = pd.DataFrame({"siren": f.siren, "stratum": f.stratum, "w": np.round(f.w, 6), "industry": f.a38,
                      "region": f.region, "ai_user": f.user, "ai_buyer": f.buy, "ai_developer": f.dev,
                      "ict_spec": f.spec, "ict_train": f.train, "fast_broadband": fast, "n_digital": nd,
                      "log_emp": np.log(np.where(f.emp18 > 0, f.emp18, 1)), "log_age": np.log(np.maximum(2018 - f.created, 1))})
    t[enter.to_numpy()].sort_values("siren").to_csv(os.path.join(folder, "truth.csv"), index=False)
    return s, p, t[enter.to_numpy()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--seed", type=int, default=1499)
    ap.add_argument("--thin-cell", action="store_true")
    a = ap.parse_args()
    s, p, t = make(a.folder, a.seed, a.thin_cell)
    w = t.w
    print(f"survey {len(s)} firms, panel {len(p)} rows, truth {len(t)} firms")
    print("weighted shares in truth: user %.4f buyer %.4f developer %.4f" % tuple(np.average(t[c], weights=w) for c in
          ["ai_user", "ai_buyer", "ai_developer"]))
