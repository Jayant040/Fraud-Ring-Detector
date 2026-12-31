"""Parsing, candidate-pair generation and pair features.

Entity resolution happens here.  Identifiers (device, SIM, payout account) are opaque hashes, so two of them can only
be "the same entity" through behaviour: an exact match, or the same person showing up behind different identifiers
(near-duplicate name + birth date, in the same area, close in time).  We generate candidate pairs from both routes and
let a model decide which pairs are the same ring.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler, Levenshtein

COLS = ["application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash", "payout_account_hash", "ifsc",
        "amount", "channel"]
_TITLE = re.compile(r"\b(mr|mrs|ms|miss|shri|smt|sri|shree|dr|late)\b")
_PUNCT = re.compile(r"[^\w\s]", re.U)


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s if s is not None else "")).lower()
    s = _PUNCT.sub(" ", s.replace("_", " "))
    s = _TITLE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _codes(series, prefix):
    s = series.astype(str).str.strip()
    bad = s.isin(["", "nan", "None", "NaN"])
    s = s.where(~bad, other=pd.Series([f"{prefix}__{i}" for i in range(len(s))], index=s.index))
    return pd.factorize(s)[0].astype(np.int64)


class Prep:
    """Column arrays used everywhere downstream (never mutated after construction)."""

    def __init__(self, df: pd.DataFrame):
        df = df.reset_index(drop=True).copy()
        for c in COLS:
            if c not in df.columns:
                df[c] = ""
        n = len(df)
        self.n, self.df = n, df
        self.ids = df["application_id"].astype(str).to_numpy()
        ts = pd.to_datetime(df["ts"], errors="coerce", utc=True)
        if ts.isna().all():
            ts = pd.Series(pd.Timestamp("2026-01-01", tz="UTC"), index=df.index)
        ts = ts.fillna(ts.dropna().median())
        self.t = ((ts - ts.min()).dt.total_seconds() / 60.0).to_numpy(dtype=np.float64)
        self.minute = ts.dt.minute.to_numpy()
        d = pd.to_datetime(df["dob"], errors="coerce")
        ok = d.notna().to_numpy()
        self.dob_ok = ok
        ordv = (d - pd.Timestamp("1900-01-01")).dt.days.to_numpy(dtype=np.float64)
        ordv = np.where(ok, ordv, -1e6 - np.arange(n))
        self.dob_ord = ordv.astype(np.int64)
        ds = d.dt.strftime("%Y%m%d").where(ok, "00000000").to_numpy()
        self.dob_str = ds
        self.dob_digits = (np.frombuffer("".join(ds).encode(), dtype=np.uint8).reshape(n, 8) - 48).astype(np.int8)
        self.dob_year = np.where(ok, d.dt.year.fillna(0).to_numpy(), 0).astype(np.int64)
        self.dob_jan1 = (ok & (d.dt.month.fillna(0).to_numpy() == 1) & (d.dt.day.fillna(0).to_numpy() == 1))
        self.name_norm = [norm_name(x) for x in df["name"]]
        toks = [s.split() if s else [""] for s in self.name_norm]
        self.first = [t[0] for t in toks]
        self.last = [t[-1] for t in toks]
        self.name_sorted = [" ".join(sorted(t)) for t in toks]
        self.dev = _codes(df["device_id"], "dev")
        self.sim = _codes(df["sim_hash"], "sim")
        self.acct = _codes(df["payout_account_hash"], "acct")
        self.dev_sz, self.sim_sz, self.acct_sz = (np.bincount(c)[c] for c in (self.dev, self.sim, self.acct))
        self.pin = pd.to_numeric(df["pin_code"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
        ifs = df["ifsc"].astype(str).str.upper().str.strip()
        self.bank = pd.factorize(ifs.str[:4])[0].astype(np.int64)
        self.branch = pd.factorize(ifs.str[5:])[0].astype(np.int64)
        self.chan = df["channel"].astype(str).str.lower().map({"android": 0, "ios": 1, "web": 2}).fillna(3).to_numpy()
        amt = pd.to_numeric(df["amount"], errors="coerce")
        self.amount = amt.fillna(amt.median() if amt.notna().any() else 0).to_numpy(dtype=np.float64)
        self.name_cnt = pd.Series(self.name_sorted).map(pd.Series(self.name_sorted).value_counts()).to_numpy()
        self.last_cnt = pd.Series(self.last).map(pd.Series(self.last).value_counts()).to_numpy()
        self.dob_cnt = pd.Series(self.dob_ord).map(pd.Series(self.dob_ord).value_counts()).to_numpy()


# ------------------------------------------------------------------ candidate generation
def _pairs_from_codes(codes, t, cap, knn):
    n = len(codes)
    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    bounds = np.flatnonzero(np.diff(sc)) + 1
    starts, ends = np.r_[0, bounds], np.r_[bounds, n]
    oi, oj = [], []
    for s, e in zip(starts, ends):
        g = e - s
        if g < 2:
            continue
        idx = order[s:e]
        if g <= cap:
            a, b = np.triu_indices(g, 1)
            oi.append(idx[a]); oj.append(idx[b])
        else:  # very large shared identifier: connect each application to its nearest neighbours in time
            idx = idx[np.argsort(t[idx], kind="stable")]
            for d in range(1, knn + 1):
                oi.append(idx[:-d]); oj.append(idx[d:])
    if not oi:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    i, j = np.concatenate(oi), np.concatenate(oj)
    return np.minimum(i, j), np.maximum(i, j)


def _dob_near(P, window=3, cap_per=250):
    oi, oj = [], []
    idxs = np.flatnonzero(P.dob_ok)
    if len(idxs) > 1:
        order = idxs[np.argsort(P.dob_ord[idxs], kind="stable")]
        so = P.dob_ord[order]
        hi = np.searchsorted(so, so + window, side="right")
        for a in range(len(order)):
            b = min(hi[a], a + 1 + cap_per)
            if b > a + 1:
                oi.append(np.full(b - a - 1, order[a])); oj.append(order[a + 1:b])
    ds = pd.Series(P.dob_str)
    keys = [ds.str.slice(0, k) + "*" + ds.str.slice(k + 1) for k in range(8)]
    y, m, d = ds.str.slice(0, 4), ds.str.slice(4, 6).astype(int), ds.str.slice(6, 8).astype(int)
    keys.append(y + pd.concat([m, d], axis=1).min(axis=1).astype(str) + pd.concat([m, d], axis=1).max(axis=1).astype(str))
    for k in keys:
        codes = pd.factorize(k)[0].astype(np.int64)
        codes = np.where(P.dob_ok, codes, -(np.arange(P.n) + 1))
        i, j = _pairs_from_codes(codes, P.t, 60, 4)
        oi.append(i); oj.append(j)
    if not oi:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    i, j = np.concatenate(oi), np.concatenate(oj)
    return np.minimum(i, j), np.maximum(i, j)


def _name_sims(P, I, J):
    a = [P.name_norm[i] for i in I]; b = [P.name_norm[j] for j in J]
    sa = [P.name_sorted[i] for i in I]; sb = [P.name_sorted[j] for j in J]
    jw = process.cpdist(a, b, scorer=JaroWinkler.normalized_similarity, workers=1)
    jws = process.cpdist(sa, sb, scorer=JaroWinkler.normalized_similarity, workers=1)
    return np.asarray(jw, np.float32), np.asarray(jws, np.float32)


def _init_match(fa, fb):
    out = np.zeros(len(fa), np.float32)
    for k, (x, y) in enumerate(zip(fa, fb)):
        if x and y and ((len(x) == 1 and y.startswith(x)) or (len(y) == 1 and x.startswith(y))):
            out[k] = 1.0
    return out


def candidates(P, cap=120, knn=8, dob_name_min=0.72, strong_name=0.93, strong_days=14):
    I, J = [], []
    for codes in (P.dev, P.sim, P.acct):
        i, j = _pairs_from_codes(codes, P.t, cap, knn)
        I.append(i); J.append(j)
    # identity route 1: near-identical birth date and a similar name
    di, dj = _dob_near(P)
    if len(di):
        k = np.unique(di * P.n + dj); di, dj = k // P.n, k % P.n
        jw, jws = _name_sims(P, di, dj)
        init = _init_match([P.first[i] for i in di], [P.first[j] for j in dj])
        keep = (np.maximum(jw, jws) >= dob_name_min) | (init > 0)
        I.append(di[keep]); J.append(dj[keep])
    # identity route 2: (almost) the same name, same pin code, close in time
    uniq, inv = np.unique(np.array(P.name_sorted, dtype=object), return_inverse=True)
    if len(uniq):
        M = process.cdist(uniq, uniq, scorer=JaroWinkler.normalized_similarity, dtype=np.float32,
                          score_cutoff=strong_name, workers=1)
        ua, ub = np.nonzero(np.triu(M > 0))
        groups = {}
        for r, u in enumerate(inv):
            groups.setdefault(int(u), []).append(r)
        for a, b in zip(ua, ub):
            ga, gb = np.array(groups[int(a)]), np.array(groups[int(b)])
            if a == b:
                if len(ga) < 2: continue
                x, y = np.triu_indices(len(ga), 1); i, j = ga[x], ga[y]
            else:
                i, j = np.repeat(ga, len(gb)), np.tile(gb, len(ga))
            ok = (P.pin[i] == P.pin[j]) & (np.abs(P.t[i] - P.t[j]) <= strong_days * 1440)
            I.append(np.minimum(i[ok], j[ok])); J.append(np.maximum(i[ok], j[ok]))
    I, J = np.concatenate(I), np.concatenate(J)
    m = I != J
    k = np.unique(I[m] * P.n + J[m])
    return (k // P.n).astype(np.int64), (k % P.n).astype(np.int64)


# ------------------------------------------------------------------ pair features
PAIR_FEATURES = [
    "sh_dev", "sh_sim", "sh_acct", "n_shared", "lg_sz_dev", "lg_sz_sim", "lg_sz_acct",
    "jw_full", "jw_sorted", "name_sim", "lev_sorted", "last_eq", "last_jw", "first_jw", "first_eq", "init_first",
    "name_exact", "lg_namecnt_min", "lg_namecnt_max", "lg_lastcnt_min",
    "dob_exact", "dob_ham", "dob_swap", "dob_dlog", "dob_same_year", "lg_dobcnt_min", "dob_jan1", "age_gap",
    "pin_eq", "pin3_eq", "pin2_eq", "bank_eq", "branch_eq", "chan_eq",
    "dt_log", "dt_lt60", "dt_lt1440", "dt_gt20d", "both_round",
    "amt_eq", "amt_rel", "family_like",
]
MONOTONE = {"sh_dev": 1, "sh_sim": 1, "sh_acct": 1, "n_shared": 1, "name_sim": 1, "dob_exact": 1}


def pair_features(P, I, J):
    n = len(I)
    f = {}
    for nm, c, sz in (("dev", P.dev, P.dev_sz), ("sim", P.sim, P.sim_sz), ("acct", P.acct, P.acct_sz)):
        sh = (c[I] == c[J]).astype(np.float32)
        f["sh_" + nm] = sh
        f["lg_sz_" + nm] = (np.log2(np.maximum(sz[I], 1)) * sh).astype(np.float32)
    f["n_shared"] = f["sh_dev"] + f["sh_sim"] + f["sh_acct"]
    jw, jws = _name_sims(P, I, J) if n else (np.zeros(0, np.float32),) * 2
    f["jw_full"], f["jw_sorted"] = jw, jws
    f["name_sim"] = np.maximum(jw, jws)
    sa = [P.name_sorted[i] for i in I]; sb = [P.name_sorted[j] for j in J]
    f["lev_sorted"] = np.asarray(process.cpdist(sa, sb, scorer=Levenshtein.normalized_similarity, workers=1), np.float32) if n else np.zeros(0, np.float32)
    la = [P.last[i] for i in I]; lb = [P.last[j] for j in J]
    fa = [P.first[i] for i in I]; fb = [P.first[j] for j in J]
    f["last_eq"] = np.array([x == y for x, y in zip(la, lb)], np.float32)
    f["last_jw"] = np.asarray(process.cpdist(la, lb, scorer=JaroWinkler.normalized_similarity, workers=1), np.float32) if n else np.zeros(0, np.float32)
    f["first_jw"] = np.asarray(process.cpdist(fa, fb, scorer=JaroWinkler.normalized_similarity, workers=1), np.float32) if n else np.zeros(0, np.float32)
    f["first_eq"] = np.array([x == y for x, y in zip(fa, fb)], np.float32)
    f["init_first"] = _init_match(fa, fb)
    f["name_exact"] = np.array([x == y for x, y in zip(sa, sb)], np.float32)
    ci, cj = P.name_cnt[I], P.name_cnt[J]
    f["lg_namecnt_min"] = np.log2(np.minimum(ci, cj)).astype(np.float32)
    f["lg_namecnt_max"] = np.log2(np.maximum(ci, cj)).astype(np.float32)
    f["lg_lastcnt_min"] = np.log2(np.minimum(P.last_cnt[I], P.last_cnt[J])).astype(np.float32)
    dd = np.abs(P.dob_ord[I] - P.dob_ord[J]).astype(np.float64)
    ham = (P.dob_digits[I] != P.dob_digits[J]).sum(1)
    f["dob_exact"] = (dd == 0).astype(np.float32)
    f["dob_ham"] = ham.astype(np.float32)
    mi, di_ = P.dob_digits[I][:, 4] * 10 + P.dob_digits[I][:, 5], P.dob_digits[I][:, 6] * 10 + P.dob_digits[I][:, 7]
    mj, dj_ = P.dob_digits[J][:, 4] * 10 + P.dob_digits[J][:, 5], P.dob_digits[J][:, 6] * 10 + P.dob_digits[J][:, 7]
    f["dob_swap"] = ((P.dob_year[I] == P.dob_year[J]) & (mi == dj_) & (di_ == mj) & (mi != di_)).astype(np.float32)
    f["dob_dlog"] = np.log1p(np.minimum(dd, 40000)).astype(np.float32)
    f["dob_same_year"] = (P.dob_year[I] == P.dob_year[J]).astype(np.float32)
    f["lg_dobcnt_min"] = np.log2(np.minimum(P.dob_cnt[I], P.dob_cnt[J])).astype(np.float32)
    f["dob_jan1"] = (P.dob_jan1[I] | P.dob_jan1[J]).astype(np.float32)
    f["age_gap"] = np.minimum(dd / 365.25, 80).astype(np.float32)
    f["pin_eq"] = (P.pin[I] == P.pin[J]).astype(np.float32)
    f["pin3_eq"] = ((P.pin[I] // 1000) == (P.pin[J] // 1000)).astype(np.float32)
    f["pin2_eq"] = ((P.pin[I] // 10000) == (P.pin[J] // 10000)).astype(np.float32)
    f["bank_eq"] = (P.bank[I] == P.bank[J]).astype(np.float32)
    f["branch_eq"] = (P.branch[I] == P.branch[J]).astype(np.float32)
    f["chan_eq"] = (P.chan[I] == P.chan[J]).astype(np.float32)
    dt = np.abs(P.t[I] - P.t[J])
    f["dt_log"] = np.log1p(dt).astype(np.float32)
    f["dt_lt60"] = (dt <= 60).astype(np.float32)
    f["dt_lt1440"] = (dt <= 1440).astype(np.float32)
    f["dt_gt20d"] = (dt > 20 * 1440).astype(np.float32)
    f["both_round"] = ((P.minute[I] == 0) & (P.minute[J] == 0)).astype(np.float32)
    f["amt_eq"] = (P.amount[I] == P.amount[J]).astype(np.float32)
    f["amt_rel"] = (np.abs(P.amount[I] - P.amount[J]) / np.maximum(np.maximum(P.amount[I], P.amount[J]), 1)).astype(np.float32)
    f["family_like"] = (f["last_eq"] * (f["age_gap"] >= 15) * f["pin_eq"]).astype(np.float32)
    return np.column_stack([f[c] for c in PAIR_FEATURES]).astype(np.float32)
