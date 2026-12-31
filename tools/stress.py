"""Stress tests: extreme corners of the generator, evaluated with the saved models."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from ringdet import metrics, pipeline, synth

pair, clu, cfg = pipeline.load_models(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))

WORLDS = {
    "heavy_decoys": dict(rep_rate=.06, fam_rate=.12, joint_rate=.03, csc_hubs=20, sim_recycle=30),
    "no_timing_cues": dict(cadence_p=0.0, round_start_p=0.0),
    "weak_identity": dict(name_var_p=.25, dob_var_p=.2),
    "tiny_rings": dict(size_mean=2.1),
    "large_rings": dict(size_mean=14),
    "organiser_like": dict(name_pool="small", pin_pool=10, banks=8, amount_mode="ladder", jan1=0, rep_rate=0, fam_rate=0,
                           joint_rate=0, csc_hubs=0, sim_recycle=0, ifsc_consistent=False, cadence_p=1.0, round_start_p=1.0),
    "dense_names": dict(name_pool="small", pin_pool=10, jan1=.05),
}
rows = []
for name, w in WORLDS.items():
    for seed in range(3):
        d = synth.generate(9000 + seed, world=w)
        out = pipeline.score_frame(d["apps"], pair, clu, cfg)
        m = metrics.score_dataset(out, d["labels"], d["apps"].application_id)
        sz = d["labels"].groupby("ring_id").size()
        m.update(world=name, seed=seed, rings=len(sz), ring_members=int(sz.sum()), pred_clusters=int((out.ring_id != "").groupby(out.ring_id).any().sum() - 1))
        rows.append(m)
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.groupby("world")[["recall@2%FPR", "ring_precision", "ring_recall", "score"]].mean().round(3))
