"""Analyst dashboard: python tools/build_dashboard.py --input applications.csv --output dashboard/dashboard.html [--labels labels.csv]

Runs the detector, then writes ONE self-contained HTML file (no network, no libraries): ranked ring list, a network
view of each ring (applications, shared identifiers, near-duplicate identities) and an evidence panel in plain language.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import networkx as nx
import numpy as np
import pandas as pd
from ringdet import metrics, pipeline

HERE = os.path.dirname(os.path.abspath(__file__))


def evidence(P, mem, ident_edges):
    out = []
    n = len(mem)
    for nm, codes, col, label in (("device", P.dev, "device_id", "device"), ("SIM", P.sim, "sim_hash", "SIM"),
                                  ("payout account", P.acct, "payout_account_hash", "payout account")):
        vals, cnt = np.unique(codes[mem], return_counts=True)
        for v, c in zip(vals, cnt):
            if c >= 2:
                out.append(f"{c} of {n} applications share one {label}")
    names = sorted({P.df['name'].iloc[i] for i in mem})
    if ident_edges: out.append(f"{ident_edges} pair(s) look like the same person under a different name or birth date")
    if len(names) < n: out.append(f"only {len(names)} distinct names across {n} applications")
    t = np.sort(P.t[mem]); span = t[-1] - t[0]
    if span <= 1440: out.append(f"all submitted within {max(1, round(span / 60))} h")
    elif span <= 14 * 1440: out.append(f"submitted over {round(span / 1440, 1)} days")
    else: out.append(f"submitted over {round(span / 1440)} days (low and slow)")
    if len(t) >= 3:
        g = np.round(np.diff(t)); vals, cnt = np.unique(g, return_counts=True)
        if cnt.max() / len(g) >= 0.6 and vals[cnt.argmax()] > 0: out.append(f"fixed rhythm: a new application every {int(vals[cnt.argmax()])} min")
    am = P.amount[mem]
    if len(set(am)) == 1: out.append(f"every application asks for ₹{int(am[0]):,}")
    pins = len(set(P.pin[mem]))
    out.append("same pin code" if pins == 1 else f"{pins} different pin codes")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", default="dashboard/dashboard.html")
    ap.add_argument("--labels"); ap.add_argument("--top", type=int, default=80)
    a = ap.parse_args()
    df = pd.read_csv(a.input, dtype=str, keep_default_na=False)
    pair, clu, cfg = pipeline.load_models(os.path.join(HERE, "..", "models"))
    out, d = pipeline.score_frame(df, pair, clu, cfg, debug=True)
    P, I, J, X, p, members, pc = d["P"], d["I"], d["J"], d["X"], d["p"], d["members"], d["pc"]
    PFI = {c: i for i, c in enumerate(pipeline.F.PAIR_FEATURES)}
    rings, stats = [], {"applications": len(df)}
    flagged = out[out.ring_id != ""]
    stats.update(rings=int(flagged.ring_id.nunique()), flagged_apps=len(flagged))
    if a.labels:
        lab = pd.read_csv(a.labels); m = metrics.score_dataset(out, lab, P.ids)
        stats["eval"] = {k: round(float(v), 3) for k, v in m.items()}
        truth = lab.set_index("application_id").ring_id.to_dict()
    for c, mem in enumerate(members):
        rid = out.ring_id.iloc[mem[0]]
        if rid == "": continue
        e = [k for k in range(len(I)) if (I[k] in set(mem)) and (J[k] in set(mem)) and p[k] >= cfg["thr_edge"]]
        G = nx.Graph(); idx = {int(i): k for k, i in enumerate(mem)}
        nodes, edges = [], []
        for i in mem:
            G.add_node(("a", int(i))); 
        ent = {}
        for typ, codes in (("dev", P.dev), ("sim", P.sim), ("acct", P.acct)):
            vals, cnt = np.unique(codes[mem], return_counts=True)
            for v, cn in zip(vals, cnt):
                if cn >= 2:
                    ent[(typ, int(v))] = [int(i) for i in mem[codes[mem] == v]]
        for (typ, v), ms in ent.items():
            for i in ms: G.add_edge(("a", i), (typ, v))
        ident = [k for k in e if X[k, PFI["n_shared"]] == 0]
        for k in ident: G.add_edge(("a", int(I[k])), ("a", int(J[k])))
        pos = nx.spring_layout(G, seed=3, k=1.2 / np.sqrt(max(1, len(G))), iterations=200)
        xs = np.array([v[0] for v in pos.values()]); ys = np.array([v[1] for v in pos.values()])
        nx_ = lambda v: float((v - xs.min()) / max(1e-9, xs.max() - xs.min()))
        ny_ = lambda v: float((v - ys.min()) / max(1e-9, ys.max() - ys.min()))
        for k, (nid, (x, y)) in enumerate(pos.items()): pass
        key2i = {nid: k for k, nid in enumerate(G.nodes())}
        for nid in G.nodes():
            x, y = pos[nid]
            if nid[0] == "a":
                r = P.df.iloc[nid[1]]
                nodes.append({"k": "app", "id": r.application_id, "x": nx_(x), "y": ny_(y), "s": round(float(out.fraud_score.iloc[nid[1]]), 3)})
            else:
                nodes.append({"k": nid[0], "id": {"dev": "device", "sim": "SIM", "acct": "account"}[nid[0]], "x": nx_(x), "y": ny_(y), "s": 0})
        for u, v in G.edges():
            t = "ident" if (u[0] == "a" and v[0] == "a") else (v[0] if u[0] == "a" else u[0])
            edges.append({"a": key2i[u], "b": key2i[v], "t": t})
        apps = []
        for i in sorted(mem, key=lambda i: P.t[i]):
            r = P.df.iloc[i]
            row = {"id": r.application_id, "ts": r.ts.replace("T", " ")[:16], "name": r["name"], "dob": r.dob, "pin": r.pin_code,
                   "amt": int(P.amount[i]), "ch": r.channel, "acct": r.payout_account_hash[-6:],
                   "s": round(float(out.fraud_score.iloc[i]), 3)}
            if a.labels: row["truth"] = truth.get(r.application_id, "")
            apps.append(row)
        rings.append({"id": rid, "size": len(mem), "score": round(float(out.fraud_score.iloc[mem].mean()), 3), "prob": round(float(pc[c]), 3),
                      "why": evidence(P, mem, len(ident)), "nodes": nodes, "edges": edges, "apps": apps})
    rings.sort(key=lambda r: r["id"])  # ids are already risk-ranked: G001 = highest risk
    stats["shown"] = min(a.top, len(rings))
    tpl = open(os.path.join(HERE, "dashboard_template.html"), encoding="utf-8").read()
    html = tpl.replace("__DATA__", json.dumps({"stats": stats, "rings": rings[:a.top]}, separators=(",", ":")))
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    open(a.output, "w", encoding="utf-8").write(html)
    print("wrote", a.output, f"{len(html) / 1024:.0f} KB", stats)


if __name__ == "__main__":
    main()
