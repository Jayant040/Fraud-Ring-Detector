"""Training / evaluation harness.

  python tools/train.py cache            # generate + featurise the training pool and test sets (cached in cache/)
  python tools/train.py lofo [family]    # leave-one-family-out: train without a family, test on rings of only that family
  python tools/train.py final            # train on the full pool, write models/
"""
import json, os, pickle, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lightgbm as lgb
import numpy as np
import pandas as pd

from ringdet import features as F, graphs as G, metrics, pipeline, synth

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "cache")
os.makedirs(CACHE, exist_ok=True)
N_POOL = int(os.environ.get("N_POOL", 60))


def pool_specs(n=N_POOL):
    out = []
    for i in range(n):
        rng = np.random.default_rng(10_000 + i)
        fams = [str(x) for x in rng.choice(synth.FAMILIES, size=int(rng.integers(3, 6)), replace=False)]
        out.append(dict(key=f"pool{i:03d}", seed=1000 + i, families=fams, ring_frac=None))
    return out


def test_specs():
    out = []
    for fi, f in enumerate(synth.FAMILIES):
        for k in range(3):
            rng = np.random.default_rng(6000 + fi * 10 + k)
            out.append(dict(key=f"fam_{f}_{k}", seed=5000 + fi * 10 + k, families=[f], ring_frac=float(rng.uniform(.03, .08))))
    for k in range(6):
        out.append(dict(key=f"mix_{k}", seed=7000 + k, families=list(synth.FAMILIES), ring_frac=None))
    return out


class DS:
    pass


def build(spec):
    path = os.path.join(CACHE, spec["key"] + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            d = pickle.load(f)
    else:
        g = synth.generate(spec["seed"], families=spec["families"], ring_frac=spec["ring_frac"])
        P = F.Prep(g["apps"]); I, J, X = pipeline.stage_pairs(P)
        ring = g["info"].set_index("application_id").ring_id.reindex(P.ids).fillna("").to_numpy().astype(object)
        y = ((ring[I] == ring[J]) & (ring[I] != "")).astype(np.float32)
        d = dict(apps=g["apps"], labels=g["labels"], info=g["info"], I=I, J=J, X=X, y=y, ring=ring, spec=spec, rings=g["rings"])
        with open(path, "wb") as f:
            pickle.dump(d, f)
    o = DS(); o.__dict__.update(d); o.P = F.Prep(o.apps)
    return o


PAIR_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=7, deterministic=True, force_row_wise=True,
                   num_threads=1, verbose=-1,
                   monotone_constraints=[F.MONOTONE.get(c, 0) for c in F.PAIR_FEATURES])
CLU_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=15, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, seed=11, deterministic=True, force_row_wise=True,
                  num_threads=1, verbose=-1)


def fit_pair(dsets, rounds=300):
    X = np.vstack([d.X for d in dsets if len(d.y)]); y = np.concatenate([d.y for d in dsets if len(d.y)])
    return lgb.train(PAIR_PARAMS, lgb.Dataset(X, y), rounds)


def cluster_rows(d, p, cfg):
    p = np.maximum(p, pipeline.identity_prior(d.X) * cfg.get("prior", 1))
    cl = G.build_clusters(d.P, d.I, d.J, p, cfg["thr_edge"], cfg["big"])
    CF, members = G.cluster_features(d.P, d.X, d.I, d.J, p, cl, cfg["thr_edge"])
    lab = G.jaccard_labels(members, d.ring) if len(members) else np.zeros(0)
    return CF, lab


def fit_stack(dsets, cfg, folds=4, verbose=True):
    """Pair model trained out-of-fold so the cluster model sees realistic (imperfect) pair probabilities."""
    CFs, labs = [], []
    for k in range(folds):
        tr = [d for i, d in enumerate(dsets) if i % folds != k]; te = [d for i, d in enumerate(dsets) if i % folds == k]
        if not te: continue
        pm = fit_pair(tr)
        for d in te:
            p = pm.predict(d.X) if len(d.I) else np.zeros(0)
            CF, lab = cluster_rows(d, p, cfg)
            if len(lab): CFs.append(CF); labs.append(lab)
    CF = np.vstack(CFs); lab = np.concatenate(labs)
    yb = (lab >= 0.5).astype(int)
    if verbose: print(f"  cluster rows {len(yb)}  positives {yb.sum()}")
    cm = lgb.train(CLU_PARAMS, lgb.Dataset(CF, yb), 250)
    return fit_pair(dsets), cm


def evaluate(d, pm, cm, cfg):
    p = pm.predict(d.X) if len(d.I) else np.zeros(0)
    score, ring, _ = pipeline.assemble(d.P, d.I, d.J, d.X, p, cm, cfg)
    out = pd.DataFrame({"application_id": d.P.ids, "fraud_score": score, "ring_id": ring})
    return metrics.score_dataset(out, d.labels, d.P.ids)


def summarise(rows):
    df = pd.DataFrame(rows)
    return df.mean(numeric_only=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    cfg = dict(pipeline.DEFAULT_CFG)
    cfg["prior"] = float(os.environ.get("PRIOR", 1))
    if cmd == "cache":
        t = time.time()
        for s in pool_specs() + test_specs():
            build(s)
        print("cached", time.time() - t)
    elif cmd == "lofo":
        pool = [build(s) for s in pool_specs()]
        fams = [sys.argv[2]] if len(sys.argv) > 2 else synth.FAMILIES
        res = {}
        for f in fams:
            tr = [d for d in pool if f not in d.spec["families"]]
            t = time.time(); pm, cm = fit_stack(tr, cfg, verbose=False)
            te = [build(s) for s in test_specs() if s["key"].startswith(f"fam_{f}_")]
            r = [evaluate(d, pm, cm, cfg) for d in te]
            res[f] = summarise(r); print(f, len(tr), "train sets", round(time.time() - t, 1), "s", res[f].round(3).to_dict(), flush=True)
        print(pd.DataFrame(res).T.round(3))
    elif cmd == "final":
        pool = [build(s) for s in pool_specs()]
        pm, cm = fit_stack(pool, cfg)
        te = [build(s) for s in test_specs() if s["key"].startswith("mix_")]
        r = [evaluate(d, pm, cm, cfg) for d in te]
        print("mixed held-out", summarise(r).round(3).to_dict())
        mdir = os.path.join(ROOT, "models"); os.makedirs(mdir, exist_ok=True)
        pm.save_model(os.path.join(mdir, "pair_model.txt")); cm.save_model(os.path.join(mdir, "cluster_model.txt"))
        with open(os.path.join(mdir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=1)
        print("saved models")
