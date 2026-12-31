#!/usr/bin/env python3
"""PS-02 One Person, Many Phones: fraud score + ring id for every loan application.

    python run.py --input applications.csv --output scores.csv

Pipeline (see README.md): entity resolution -> pair-link model -> graph clustering -> cluster model -> scores.
Deterministic, CPU only, no network.  If anything unexpected happens we fall back to the exact-match baseline so a
valid scores.csv is always written.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def baseline(rows):
    """Exact-identifier union-find (the starter-kit baseline); only used as a last-resort fallback."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, r in enumerate(rows):
        for field in ("device_id", "sim_hash", "payout_account_hash"):
            key = (field, r.get(field, ""))
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for i, r in enumerate(rows):
        g = groups[find(i)]
        out.append((r["application_id"], min(1.0, (len(g) - 1) / 10), "G%05d" % min(g) if len(g) >= 3 else ""))
    return out


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["application_id", "fraud_score", "ring_id"])
        for a, s, g in rows:
            w.writerow([a, "%.6f" % s, g])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    try:
        import numpy as np
        import pandas as pd
        np.random.seed(0)
        from ringdet import pipeline
        df = pd.read_csv(a.input, dtype=str, keep_default_na=False)
        pair, clu, cfg = pipeline.load_models(os.path.join(HERE, "models"))
        out = pipeline.score_frame(df, pair, clu, cfg)
        write(a.output, list(zip(out.application_id, out.fraud_score, out.ring_id)))
    except Exception as e:  # never leave the evaluator without an output file
        print("detector failed (%r); writing baseline output" % (e,), file=sys.stderr)
        with open(a.input, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        write(a.output, baseline(rows))


if __name__ == "__main__":
    main()
