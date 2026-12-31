"""End-to-end inference: applications -> pair links -> clusters -> scores."""
from __future__ import annotations

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features as F
from . import graphs as G

DEFAULT_CFG = {"thr_edge": 0.5, "ring_thr": 0.5, "big": 40}


def load_models(model_dir):
    pair = lgb.Booster(model_file=os.path.join(model_dir, "pair_model.txt"))
    clu = lgb.Booster(model_file=os.path.join(model_dir, "cluster_model.txt"))
    cfg = dict(DEFAULT_CFG)
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg.update(json.load(f))
    return pair, clu, cfg


_PF = {c: i for i, c in enumerate(F.PAIR_FEATURES)}


def identity_prior(X):
    """Rule-based link score for the 'same person, fresh everything' pattern (no shared device/SIM/account).

    Independent of the learned model so that a ring made only of near-duplicate identities is still caught even if the
    training data never contained one: similar name, matching birth date, applied within two weeks.
    """
    if len(X) == 0:
        return np.zeros(0)
    ns = X[:, _PF["n_shared"]]
    nm = np.maximum(X[:, _PF["name_sim"]], np.where((X[:, _PF["init_first"]] > 0) & (X[:, _PF["last_eq"]] > 0), 0.95, 0.0))
    s_n = np.clip((nm - 0.88) / 0.10, 0, 1)
    near = (X[:, _PF["dob_ham"]] <= 1) | (X[:, _PF["dob_swap"]] > 0)
    s_d = np.where(X[:, _PF["dob_exact"]] > 0, 1.0, np.where(near, 0.85, 0.0))
    dt = np.expm1(X[:, _PF["dt_log"]])
    s_t = np.clip(1 - (dt - 1440) / (6 * 1440), 0, 1)
    s_c = np.clip(1.0 - (X[:, _PF["lg_namecnt_min"]] - 2.0) / 3.0, 0.3, 1.0)  # very common names are weaker evidence
    return np.where(ns == 0, 0.95 * s_n * s_d * s_t * s_c, 0.0)


def hybrid(p_model, X):
    return np.maximum(p_model, identity_prior(X))


def stage_pairs(P):
    I, J = F.candidates(P)
    X = F.pair_features(P, I, J) if len(I) else np.zeros((0, len(F.PAIR_FEATURES)), np.float32)
    return I, J, X


def assemble(P, I, J, X, p_model, clu_model, cfg):
    """Clusters + cluster model -> per-application score and ring label."""
    n = P.n
    prior = identity_prior(X) * float(cfg.get("prior", 1))
    p = np.maximum(p_model, prior)
    cl = G.build_clusters(P, I, J, p, cfg["thr_edge"], cfg["big"])
    CF, members = G.cluster_features(P, X, I, J, p, cl, cfg["thr_edge"])
    pc = clu_model.predict(CF) if len(members) else np.zeros(0)
    if len(members):  # identity-only clusters: the rule's weakest link, discounted for pairs
        ecl = np.where((p >= cfg["thr_edge"]) & (cl[I] == cl[J]) & (cl[I] >= 0), cl[I], -1)
        ident = X[:, _PF["n_shared"]] == 0
        for c, mem in enumerate(members):
            e = ecl == c
            if e.any() and ident[e].all():
                pc[c] = max(pc[c], float(prior[e].min()) * (0.3 if len(mem) == 2 else 1.0))
    maxp = np.zeros(n)
    if len(I):
        np.maximum.at(maxp, I, p); np.maximum.at(maxp, J, p)
    score = 0.04 * maxp
    ring = np.full(n, "", dtype=object)
    for c, mem in enumerate(members):
        score[mem] = np.maximum(score[mem], pc[c] * (0.85 + 0.15 * maxp[mem]))
    # Ring ids are numbered by risk: G001 is the highest-scoring ring, then by size, then by position in the file.
    flagged = [c for c in range(len(members)) if pc[c] >= cfg["ring_thr"]]
    flagged.sort(key=lambda c: (-round(float(score[members[c]].mean()), 6), -len(members[c]), int(members[c].min())))
    width = max(3, len(str(len(flagged))))
    for rank, c in enumerate(flagged, 1):
        ring[members[c]] = f"G{rank:0{width}d}"
    return score, ring, {"cl": cl, "members": members, "pc": pc, "CF": CF, "maxp": maxp}


def score_frame(df, pair_model, clu_model, cfg, debug=False):
    P = F.Prep(df)
    I, J, X = stage_pairs(P)
    p = pair_model.predict(X) if len(I) else np.zeros(0)
    score, ring, dbg = assemble(P, I, J, X, p, clu_model, cfg)
    p = np.maximum(p, identity_prior(X))
    out = pd.DataFrame({"application_id": P.ids, "fraud_score": np.clip(score, 0, 1), "ring_id": ring})
    if debug:
        dbg.update({"P": P, "I": I, "J": J, "X": X, "p": p})
        return out, dbg
    return out
