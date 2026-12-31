"""Ablation on held-out datasets: what does each stage add?"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("N_POOL", "110")
import numpy as np, pandas as pd
import train
from ringdet import metrics, pipeline

ROOT = train.ROOT
pm, cm, cfg = pipeline.load_models(os.path.join(ROOT, "models"))

class AllOnes:
    def predict(self, X): return np.ones(len(X))

def baseline_scores(d):
    from run import baseline
    rows = baseline(d.apps.to_dict("records"))
    return pd.DataFrame(rows, columns=["application_id", "fraud_score", "ring_id"])

def variant(d, name):
    if name == "starter baseline": return baseline_scores(d)
    p = pm.predict(d.X) if len(d.I) else np.zeros(0)
    c = dict(cfg)
    if name == "pair links only (no cluster model, no prior)":
        c["prior"] = 0; score, ring, _ = pipeline.assemble(d.P, d.I, d.J, d.X, p, AllOnes(), c)
    elif name == "pair + cluster model (no identity prior)":
        c["prior"] = 0; score, ring, _ = pipeline.assemble(d.P, d.I, d.J, d.X, p, cm, c)
    else:
        score, ring, _ = pipeline.assemble(d.P, d.I, d.J, d.X, p, cm, c)
    return pd.DataFrame({"application_id": d.P.ids, "fraud_score": score, "ring_id": ring})

sets = [train.build(s) for s in train.test_specs() if s["key"].startswith("mix_")]
rows = []
for name in ["starter baseline", "pair links only (no cluster model, no prior)", "pair + cluster model (no identity prior)", "full system"]:
    r = pd.DataFrame([metrics.score_dataset(variant(d, name), d.labels, d.P.ids) for d in sets]).mean()
    rows.append({"variant": name, **r.round(3).to_dict()})
df = pd.DataFrame(rows); print(df.to_string(index=False))
df.to_json(os.path.join(ROOT, "report", "ablation.json"), orient="records", indent=1)
