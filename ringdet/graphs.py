"""Graph stage: link graph -> clusters -> cluster-level features."""
from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .features import PAIR_FEATURES

PF = {c: i for i, c in enumerate(PAIR_FEATURES)}

CLUSTER_FEATURES = [
    "size", "lg_size", "n_edges", "density", "edges_per_node", "cyclomatic",
    "p_mean", "p_min", "p_max",
    "e_dev", "e_sim", "e_acct", "e_identity_only", "types_present", "n_dev_groups", "n_sim_groups", "n_acct_groups",
    "max_group_share", "max_deg_share",
    "name_sim_mean", "name_sim_hi", "last_eq_mean", "uniq_name_frac", "last_conc", "first_conc",
    "dob_exact_frac", "dob_near_frac", "age_gap_mean", "dob_year_std",
    "lg_span", "lg_gap_med", "gap_cv", "gap_mode_frac", "start_round", "minute0_frac",
    "amt_cv", "amt_same_frac", "amt_mean", "pin_uniq_frac", "pin_max_share", "chan_max_share", "bank_uniq_frac",
    "family_like", "lastpin_eq",
]


def build_clusters(P, I, J, p, thr, big=40, seed=7):
    """Connected components of the edges with p >= thr; big components are split with Louvain."""
    n = P.n
    m = p >= thr
    cl = np.full(n, -1, dtype=np.int64)
    if not m.any():
        return cl
    A = sp.coo_matrix((np.ones(int(m.sum())), (I[m], J[m])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    order = np.argsort(lab, kind="stable")
    bounds = np.flatnonzero(np.diff(lab[order])) + 1
    groups = np.split(order, bounds)
    nxt = 0
    ei, ej, ew = I[m], J[m], p[m]
    for g in groups:
        if len(g) < 2:
            continue
        if len(g) <= big:
            cl[g] = nxt; nxt += 1
            continue
        inside = np.isin(ei, g)
        G = nx.Graph()
        G.add_nodes_from(sorted(int(x) for x in g))
        for a, b, w in sorted(zip(ei[inside].tolist(), ej[inside].tolist(), ew[inside].tolist())):
            G.add_edge(a, b, weight=float(w))
        comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed)
        for cset in sorted((sorted(c) for c in comms), key=lambda c: c[0]):
            if len(cset) >= 2:
                cl[np.array(cset)] = nxt; nxt += 1
    return cl


def _gini_free_share(codes):
    _, cnt = np.unique(codes, return_counts=True)
    return cnt


def cluster_features(P, X, I, J, p, cl, thr):
    """One feature row per cluster (cluster ids are 0..K-1).  Returns (features, members list)."""
    K = int(cl.max()) + 1 if (cl >= 0).any() else 0
    if K == 0:
        return np.zeros((0, len(CLUSTER_FEATURES)), np.float32), []
    ecl = np.where((p >= thr) & (cl[I] == cl[J]) & (cl[I] >= 0), cl[I], -1)
    eorder = np.argsort(ecl, kind="stable")
    es = ecl[eorder]
    ebounds = {}
    pos = np.searchsorted(es, np.arange(K), side="left"); pos2 = np.searchsorted(es, np.arange(K), side="right")
    members = [np.flatnonzero(cl == c) for c in range(K)]
    out = np.zeros((K, len(CLUSTER_FEATURES)), np.float32)
    for c in range(K):
        mem = members[c]; n = len(mem)
        eidx = eorder[pos[c]:pos2[c]]
        m = len(eidx)
        Xe, pe = X[eidx], p[eidx]
        r = {}
        r["size"] = n; r["lg_size"] = np.log2(n); r["n_edges"] = m
        r["density"] = m / (n * (n - 1) / 2.0); r["edges_per_node"] = m / n; r["cyclomatic"] = max(0, m - n + 1)
        r["p_mean"], r["p_min"], r["p_max"] = pe.mean(), pe.min(), pe.max()
        r["e_dev"], r["e_sim"], r["e_acct"] = (Xe[:, PF["sh_" + k]].mean() for k in ("dev", "sim", "acct"))
        r["e_identity_only"] = (Xe[:, PF["n_shared"]] == 0).mean()
        tp, ng, mx = 0, {}, 0.0
        for nm, codes in (("dev", P.dev), ("sim", P.sim), ("acct", P.acct)):
            cnt = np.unique(codes[mem], return_counts=True)[1]
            ng[nm] = int((cnt >= 2).sum()); tp += int(ng[nm] > 0); mx = max(mx, cnt.max() / n)
        r["types_present"] = tp; r["n_dev_groups"], r["n_sim_groups"], r["n_acct_groups"] = ng["dev"], ng["sim"], ng["acct"]
        r["max_group_share"] = mx
        loc = {int(v): k for k, v in enumerate(mem)}
        deg = np.zeros(n)
        for a, b in zip(I[eidx], J[eidx]):
            deg[loc[int(a)]] += 1; deg[loc[int(b)]] += 1
        r["max_deg_share"] = deg.max() / max(1, n - 1)
        r["name_sim_mean"] = Xe[:, PF["name_sim"]].mean(); r["name_sim_hi"] = (Xe[:, PF["name_sim"]] >= .85).mean()
        r["last_eq_mean"] = Xe[:, PF["last_eq"]].mean()
        names = [P.name_sorted[i] for i in mem]; lasts = [P.last[i] for i in mem]; firsts = [P.first[i] for i in mem]
        r["uniq_name_frac"] = len(set(names)) / n
        r["last_conc"] = max(lasts.count(x) for x in set(lasts)) / n
        r["first_conc"] = max(firsts.count(x) for x in set(firsts)) / n
        r["dob_exact_frac"] = Xe[:, PF["dob_exact"]].mean()
        near = (Xe[:, PF["dob_ham"]] <= 1) | (Xe[:, PF["dob_swap"]] > 0) | (Xe[:, PF["dob_dlog"]] <= np.log1p(3))
        r["dob_near_frac"] = near.mean(); r["age_gap_mean"] = Xe[:, PF["age_gap"]].mean()
        yr = P.dob_year[mem]; yr = yr[yr > 0]
        r["dob_year_std"] = float(yr.std()) if len(yr) > 1 else 0.0
        tt = np.sort(P.t[mem]); gaps = np.diff(tt)
        r["lg_span"] = np.log1p(tt[-1] - tt[0]); r["lg_gap_med"] = np.log1p(np.median(gaps))
        r["gap_cv"] = gaps.std() / gaps.mean() if gaps.mean() > 0 else 0.0
        if len(gaps) >= 2:
            _, cnt = np.unique(np.round(gaps), return_counts=True); r["gap_mode_frac"] = cnt.max() / len(gaps)
        else:
            r["gap_mode_frac"] = 0.0
        r["start_round"] = float(P.minute[mem[np.argmin(P.t[mem])]] == 0); r["minute0_frac"] = (P.minute[mem] == 0).mean()
        am = P.amount[mem]
        r["amt_cv"] = am.std() / am.mean() if am.mean() > 0 else 0.0
        r["amt_same_frac"] = np.unique(am, return_counts=True)[1].max() / n; r["amt_mean"] = am.mean() / 50000.0
        r["pin_uniq_frac"] = len(np.unique(P.pin[mem])) / n; r["pin_max_share"] = np.unique(P.pin[mem], return_counts=True)[1].max() / n
        r["chan_max_share"] = np.unique(P.chan[mem], return_counts=True)[1].max() / n
        r["bank_uniq_frac"] = len(np.unique(P.bank[mem])) / n
        r["family_like"] = Xe[:, PF["family_like"]].mean(); r["lastpin_eq"] = (Xe[:, PF["last_eq"]] * Xe[:, PF["pin_eq"]]).mean()
        out[c] = [r[k] for k in CLUSTER_FEATURES]
    return out, members


def jaccard_labels(members, ring_arr):
    """Best Jaccard of each cluster with a true ring (ring_arr: per-row ring id string, '' for none)."""
    best = np.zeros(len(members), np.float32)
    sizes = {}
    for r in ring_arr:
        if r: sizes[r] = sizes.get(r, 0) + 1
    for c, mem in enumerate(members):
        rs = [ring_arr[i] for i in mem if ring_arr[i]]
        if not rs: continue
        for r in set(rs):
            inter = rs.count(r); union = len(mem) + sizes[r] - inter
            best[c] = max(best[c], inter / union)
    return best
