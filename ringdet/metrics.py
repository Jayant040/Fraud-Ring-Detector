"""Scoring exactly as described in the PS-02 brief ."""
from __future__ import annotations

import numpy as np
import pandas as pd


def recall_at_fpr(scores, is_ring, fpr=0.02):
    scores = np.asarray(scores, float); is_ring = np.asarray(is_ring, bool)
    neg = np.sort(scores[~is_ring])[::-1]
    k = int(np.floor(fpr * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf  # flag strictly above the (k+1)-th highest negative
    return float((scores[is_ring] > thr).mean()) if is_ring.any() else 0.0


def ring_pr(pred_ring, true_ring, thr=0.5):
    """pred_ring/true_ring: arrays of ids ('' or NaN = none).  Precision over predicted clusters, recall over true rings."""
    pr = pd.Series(pred_ring).fillna("").astype(str).to_numpy(); tr = pd.Series(true_ring).fillna("").astype(str).to_numpy()
    pg = {g: set(np.flatnonzero(pr == g)) for g in set(pr) if g}
    tg = {g: set(np.flatnonzero(tr == g)) for g in set(tr) if g}
    if not tg:
        return 0.0, 0.0
    jac = {(a, b): len(pg[a] & tg[b]) / len(pg[a] | tg[b]) for a in pg for b in tg if pg[a] & tg[b]}
    pm = {a for (a, b), j in jac.items() if j >= thr}; tm = {b for (a, b), j in jac.items() if j >= thr}
    return (len(pm) / len(pg) if pg else 0.0), len(tm) / len(tg)


def score_dataset(scores_df, labels_df, apps_ids):
    """scores_df: application_id,fraud_score,ring_id; labels_df: application_id,ring_id.  Returns dict of metrics."""
    ids = pd.Index(apps_ids)
    lab = labels_df.set_index("application_id").ring_id.reindex(ids).fillna("")
    s = scores_df.set_index("application_id").reindex(ids)
    is_ring = (lab != "").to_numpy()
    rec = recall_at_fpr(s.fraud_score.fillna(0).to_numpy(), is_ring)
    pp, rr = ring_pr(s.ring_id.fillna("").to_numpy(), lab.to_numpy())
    return {"recall@2%FPR": rec, "ring_precision": pp, "ring_recall": rr, "score": 50 * rec + 25 * pp + 25 * rr}
