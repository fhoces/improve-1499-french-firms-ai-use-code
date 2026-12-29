"""From the ICT survey of 2019 and the balance-sheet panel to Table 3 of Calvino and Fontanelli (2024).

Written by the census project from the paper alone (Section 3, Equation 1, Table 3). Never run on the authors' data.
Every open choice is a switch in code/settings.tsv; the column names of the real files go in inputs/columns.tsv.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm


class InputStop(Exception):
    """An input is missing or does not have the shape the paper describes."""


# ---------------------------------------------------------------- settings and inputs

def read_settings(path, overrides=()):
    st = pd.read_csv(path, sep="\t", dtype=str)
    sw = dict(zip(st["switch"], st["default"]))
    allowed = {r["switch"]: [r["default"]] + str(r["alternatives"]).split(",") for _, r in st.iterrows()}
    for o in overrides:
        k, v = o.split("=", 1)
        if k not in sw:
            raise InputStop(f"unknown switch {k}")
        if v not in allowed[k]:
            raise InputStop(f"switch {k}: value {v} not in {allowed[k]}")
        sw[k] = v
    return sw, st


def read_columns(folder):
    p = os.path.join(folder, "columns.tsv")
    if not os.path.exists(p):
        raise InputStop(f"missing {p}")
    cm = pd.read_csv(p, sep="\t", dtype=str)
    cols = {(r.file, r.role): r.column for r in cm.itertuples()}
    return cols


def load(folder):
    cols = read_columns(folder)
    paths = {k: os.path.join(folder, cols[("file", k)]) for k in ("survey", "balance")}
    for k, p in paths.items():
        if not os.path.exists(p):
            raise InputStop(f"missing input file for {k}: {p}")
    a38p = os.path.join(folder, "nace2_to_a38.tsv")
    if not os.path.exists(a38p):
        raise InputStop(f"missing {a38p}")
    # every column read as text: Siren codes keep their leading zeros, blanks stay blank
    sv = pd.read_csv(paths["survey"], dtype=str, keep_default_na=False, na_values=[""])
    bs = pd.read_csv(paths["balance"], dtype=str, keep_default_na=False, na_values=[""])
    a38 = pd.read_csv(a38p, sep="\t", dtype=str)
    for (f, role), c in cols.items():
        if f == "survey" and c not in sv.columns:
            raise InputStop(f"survey file lacks column {c} ({role})")
        if f == "balance" and c not in bs.columns:
            raise InputStop(f"balance-sheet file lacks column {c} ({role})")
    return sv, bs, a38, cols


# ---------------------------------------------------------------- building the analysis file

def yesno(s, cols):
    yes, no = cols[("code", "yes")], cols[("code", "no")]
    bad = s.notna() & ~s.isin([yes, no])
    if bad.any():
        raise InputStop(f"answer codes other than {yes}/{no}: {sorted(s[bad].unique())[:5]}")
    return s.map({yes: 1.0, no: 0.0})


def survey_vars(sv, a38, cols, sw):
    c = lambda role: sv[cols[("survey", role)]]
    out = pd.DataFrame({"siren": c("siren").str.strip()})
    if out.siren.isna().any() or out.siren.duplicated().any():
        raise InputStop("survey: blank or repeated Siren codes")
    if not out.siren.str.fullmatch(r"\d{9}").all():
        raise InputStop("survey: Siren codes must be 9 digits as text")
    out["stratum"] = c("stratum")
    out["w"] = pd.to_numeric(c("weight"))
    if out.w.isna().any() or (out.w <= 0).any():
        raise InputStop("survey: blank or non-positive weights")
    m = dict(zip(a38.nace2, a38.a38))
    n2 = c("nace2").str.zfill(2)
    if (~n2.isin(m.keys())).any():
        raise InputStop(f"NACE codes not in the A38 map: {sorted(n2[~n2.isin(m.keys())].unique())[:5]}")
    out["industry"] = n2.map(m)
    out["region"] = c("region")

    use = yesno(c("ai_use"), cols)
    inh, off, cus = (yesno(c(r), cols) for r in ("ai_src_inhouse", "ai_src_offshelf", "ai_src_custom"))
    ext = np.where((off == 1) | (cus == 1), 1.0, np.where((off == 0) & (cus == 0), 0.0, np.nan))
    out["ai_user"] = use
    # footnote 11: a firm can be both buyer and developer. Non-users are 0 on both. For a user: buyer = 1 if either
    # external item is yes, 0 if both are no, missing otherwise; developer = the in-house item, missing if blank.
    out["ai_buyer"] = np.where(use == 0, 0.0, np.where(use == 1, ext, np.nan))
    out["ai_developer"] = np.where(use == 0, 0.0, np.where(use == 1, inh, np.nan))

    web, edi = yesno(c("esale_web"), cols), yesno(c("esale_edi"), cols)
    if sw["ecommerce"] == "web_or_edi":
        ecom = np.where((web == 1) | (edi == 1), 1.0, np.where((web == 0) & (edi == 0), 0.0, np.nan))
    else:  # web_only
        ecom = web.to_numpy()
    out["n_digital"] = yesno(c("erp"), cols) + yesno(c("crm"), cols) + ecom

    fixed = yesno(c("broadband_fixed"), cols)
    speed = pd.to_numeric(c("broadband_speed"))
    top = float(cols[("code", "speed_fast")])
    if sw["fast_broadband"] == "top_class":
        fast_if = (speed >= top).astype(float)
    else:  # from_30: one class below the top (30 to 100 Mbit/s) also counts
        fast_if = (speed >= top - 1).astype(float)
    fast_if[speed.isna()] = np.nan
    out["fast_broadband"] = np.where(fixed == 0, 0.0, np.where(fixed == 1, fast_if, np.nan))

    out["ict_spec"] = yesno(c("ict_spec"), cols)
    out["ict_train"] = yesno(c("ict_train"), cols)
    return out


def balance_vars(bs, cols, sw):
    c = lambda role: bs[cols[("balance", role)]]
    p = pd.DataFrame({
        "siren": c("siren").str.strip(),
        "year": pd.to_numeric(c("year")).astype("Int64"),
        "emp": pd.to_numeric(c("employment")),
        "va": pd.to_numeric(c("value_added")),
        "created": pd.to_numeric(c("creation_year")),
    })
    if not p.siren.str.fullmatch(r"\d{9}").all():
        raise InputStop("balance sheets: Siren codes must be 9 digits as text")
    if p.duplicated(["siren", "year"]).any():
        raise InputStop("balance sheets: repeated Siren and year")
    cr = p.groupby("siren").created.agg(["min", "max"])
    if (cr["min"] != cr["max"]).any():
        raise InputStop("balance sheets: year of creation differs across years of one firm")
    ys = int(sw["year_size"])
    size = p[p.year == ys][["siren", "emp"]].rename(columns={"emp": "emp_size"})
    firm = cr[["min"]].rename(columns={"min": "created"}).reset_index()
    y19 = p[p.year == 2019][["siren", "emp", "va"]].rename(columns={"emp": "emp19", "va": "va19"})
    firm["y0"] = np.maximum(2011, firm.created)
    init = p.merge(firm[["siren", "y0"]], on="siren")
    init = init[init.year == init.y0][["siren", "emp", "va"]].rename(columns={"emp": "emp0", "va": "va0"})
    firm = firm.merge(size, on="siren", how="left").merge(y19, on="siren", how="left").merge(init, on="siren", how="left")
    age = 2018 - firm.created + int(sw["age_offset"])
    firm["log_emp"] = np.where(firm.emp_size > 0, np.log(firm.emp_size.where(firm.emp_size > 0)), np.nan)
    firm["log_age"] = np.where(age > 0, np.log(age.where(age > 0)), np.nan)
    firm["prod_ok"] = ((firm.emp19 > 0) & (firm.va19 > 0) & (firm.emp0 > 0) & (firm.va0 > 0)).astype(float)
    return firm[["siren", "log_emp", "log_age", "prod_ok"]]


REGRESSORS = ["log_emp", "log_age", "ict_spec", "ict_train", "fast_broadband", "n_digital"]
OUTCOMES = ["ai_user", "ai_buyer", "ai_developer"]


def build_analysis(sv, bs, a38, cols, sw):
    s = survey_vars(sv, a38, cols, sw)
    f = balance_vars(bs, cols, sw)
    d = s.merge(f, on="siren", how="left", validate="one_to_one", indicator=True)
    steps = [("survey firms", len(d))]
    keep = d["_merge"] == "both"
    steps.append(("matched to balance sheets by Siren", int(keep.sum())))
    need = OUTCOMES + REGRESSORS + ["industry", "region", "stratum", "w"]
    keep &= d[need].notna().all(axis=1)
    steps.append(("every Equation 1 variable present (employment > 0, age > 0)", int(keep.sum())))
    if sw["sample"] == "common":
        keep &= d.prod_ok == 1
        steps.append(("positive value added and employment in 2019 and in the initial year", int(keep.sum())))
    a = d[keep].drop(columns=["_merge", "prod_ok"]).reset_index(drop=True)
    return a, steps


# ---------------------------------------------------------------- estimation

def design(a, controls):
    names = ["log_emp", "log_age"] + (REGRESSORS[2:] if controls else [])
    X = a[names].astype(float).copy()
    for fe in ("industry", "region"):
        dm = pd.get_dummies(a[fe], prefix=fe, dtype=float)
        dm = dm[sorted(dm.columns)].iloc[:, 1:]  # first level is the base, as Stata's i.var
        X = pd.concat([X, dm], axis=1)
    X["_cons"] = 1.0
    return X, names


def drop_perfect(X, y, names):
    """Stata's rule for a probit: a 0/1 regressor whose 1s all have y = 0 (or all y = 1) predicts the outcome
    perfectly; the dummy and those observations are dropped. Repeated until none is left."""
    keep = np.ones(len(y), bool)
    dropped = []
    while True:
        hit = None
        for col in X.columns:
            if col in names or col == "_cons":
                continue
            on = (X[col].to_numpy() == 1) & keep
            if on.sum() == 0:
                continue
            yy = y[on]
            if yy.min() == yy.max():
                hit = col
                break
        if hit is None:
            break
        keep &= ~(X[hit].to_numpy() == 1)
        X = X.drop(columns=[hit])
        dropped.append(hit)
    # columns that became all zero in the kept sample
    zero = [c for c in X.columns if c not in names and c != "_cons" and X.loc[keep, c].abs().sum() == 0]
    X = X.drop(columns=zero)
    return X, keep, dropped + zero


def probit_fit(X, y, w, tol=1e-12, maxit=100):
    b = np.zeros(X.shape[1])
    q = 2 * y - 1
    for _ in range(maxit):
        xb = X @ b
        lam = q * np.exp(norm.logpdf(q * xb) - norm.logcdf(q * xb))
        g = X.T @ (w * lam)
        H = -(X * (w * lam * (lam + xb))[:, None]).T @ X
        step = np.linalg.solve(H, g)
        b = b - step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("probit did not converge")
    xb = X @ b
    lam = q * np.exp(norm.logpdf(q * xb) - norm.logcdf(q * xb))
    H = -(X * (w * lam * (lam + xb))[:, None]).T @ X
    scores = X * (w * lam)[:, None]
    ll = np.sum(w * norm.logcdf(q * xb))
    return b, H, scores, ll


def cluster_meat(scores, groups):
    g = pd.Series(range(len(groups))).groupby(np.asarray(groups)).indices
    S = np.vstack([scores[idx].sum(axis=0) for idx in g.values()])
    return S.T @ S, len(g)


def estimate(a, outcome, controls, sw):
    X, names = design(a, controls)
    y = a[outcome].to_numpy(float)
    w = a["w"].to_numpy(float) if sw["weights"] == "survey" else np.ones(len(a))
    if sw["model"] == "probit":
        X, keep, dropped = drop_perfect(X, y, names)
    else:
        keep, dropped = np.ones(len(y), bool), []
    Xk, yk, wk = X[keep].to_numpy(), y[keep], w[keep]
    groups = a.loc[keep, "stratum"].to_numpy() if sw["clusters"] == "stratum" else np.arange(keep.sum())
    n, k = Xk.shape
    if sw["model"] == "probit":
        b, H, scores, ll = probit_fit(Xk, yk, wk)
        Hinv = np.linalg.inv(-H)
        meat, G = cluster_meat(scores, groups)
        V = (G / (G - 1)) * Hinv @ meat @ Hinv
        p0 = np.sum(wk * yk) / np.sum(wk)
        ll0 = np.sum(wk * (yk * np.log(p0) + (1 - yk) * np.log(1 - p0)))
        fit = 1 - ll / ll0
        xb = Xk @ b
        pdf = norm.pdf(xb)
        sw_ = wk / wk.sum()
        ame, se = {}, {}
        for j, nm in enumerate(names):
            binary = set(np.unique(Xk[:, j])) <= {0.0, 1.0}
            if binary and sw["ame_dummies"] == "discrete":
                x1, x0 = Xk.copy(), Xk.copy()
                x1[:, j], x0[:, j] = 1, 0
                ame[nm] = np.sum(sw_ * (norm.cdf(x1 @ b) - norm.cdf(x0 @ b)))
                J = (sw_[:, None] * (norm.pdf(x1 @ b)[:, None] * x1 - norm.pdf(x0 @ b)[:, None] * x0)).sum(axis=0)
            else:
                ame[nm] = np.sum(sw_ * pdf) * b[j]
                J = b[j] * (sw_ * pdf * (-xb)) @ Xk
                J[j] += np.sum(sw_ * pdf)
            se[nm] = float(np.sqrt(J @ V @ J))
    else:  # weighted linear probability model, Stata's regress with pweights and clusters
        XtW = Xk.T * wk
        A = np.linalg.inv(XtW @ Xk)
        b = A @ (XtW @ yk)
        u = yk - Xk @ b
        meat, G = cluster_meat(Xk * (wk * u)[:, None], groups)
        qc = (G / (G - 1)) * ((n - 1) / (n - k)) if sw["clusters"] == "stratum" else n / (n - k)
        V = qc * A @ meat @ A
        ybar = np.sum(wk * yk) / wk.sum()
        fit = 1 - np.sum(wk * u ** 2) / np.sum(wk * (yk - ybar) ** 2)
        ame = {nm: b[j] for j, nm in enumerate(names)}
        se = {nm: float(np.sqrt(V[j, j])) for j, nm in enumerate(names)}
    return {"ame": ame, "se": se, "n": int(keep.sum()), "fit": float(fit), "clusters": int(G),
            "dropped": dropped}


MODELS = [  # Table 3: Models 1-2 AI users, 3-4 buyers, 5-6 developers; even models add the ICT controls
    (1, "ai_user", False), (2, "ai_user", True), (3, "ai_buyer", False),
    (4, "ai_buyer", True), (5, "ai_developer", False), (6, "ai_developer", True),
]


def stars(b, se):
    z = abs(b / se)
    p = 2 * norm.sf(z)
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def table3(a, sw):
    rows = []
    info = {}
    for m, outcome, controls in MODELS:
        r = estimate(a, outcome, controls, sw)
        info[m] = r
        for nm in r["ame"]:
            rows.append({"model": m, "outcome": outcome, "term": nm, "ame": r["ame"][nm], "se": r["se"][nm],
                         "stars": stars(r["ame"][nm], r["se"][nm]), "n": r["n"], "fit": r["fit"],
                         "clusters": r["clusters"]})
    return pd.DataFrame(rows), info
