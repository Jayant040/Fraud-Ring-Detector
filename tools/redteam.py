"""Independent red-team datasets: ring mechanics and benign look-alikes that are NOT in the training generator.

Rings are injected into an ordinary synthetic background by overwriting benign singleton rows.
"""
import datetime as dt, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from ringdet import metrics, pipeline, synth
from ringdet.synth import Gen, hexid, vary_name, vary_dob, WINDOW_MIN, BASE


def rt_exact_dupes(g, k):
    r = g.r; p, ids, t0 = g.person(), g.new_ids(), g.times(1, "burst")[0]
    amt = g.amount()
    return [g.row(p, ids, t0 + i * int(r.integers(2, 25)), amount=amt) for i in range(k)]


def rt_family_fraud(g, k):
    r = g.r; sur, pin, dev = g.lasts[int(r.integers(len(g.lasts)))], g.pin(), "d_" + hexid(r)
    head = dt.date(1970, 1, 1) + dt.timedelta(days=int(r.integers(0, 20 * 365)))
    rows = []
    for i, t in enumerate(g.times(k, "burst")):
        p = g.person(surname=sur); p["pin"] = pin
        p["dob"] = head + dt.timedelta(days=int(r.integers(-10, 36)) * 365)
        ids = g.new_ids(); ids["device"] = dev
        rows.append(g.row(p, ids, t))
    return rows


def rt_sim_acct_swap(g, k):
    r = g.r; rows, prev = [], None
    for i, t in enumerate(g.times(k, "days")):
        ids = g.new_ids()
        if prev:
            ids["device"] = prev["device"] if i % 2 == 0 else ids["device"]
            ids["sim"] = prev["sim"] if i % 2 == 1 else ids["sim"]
            ids["acct"] = prev["acct"] if i % 3 != 0 else ids["acct"]
        prev = ids; rows.append(g.row(g.person(), ids, t))
    return rows


def rt_twin_hub(g, k):
    r = g.r; base, dev, rows = g.person(), "d_" + hexid(r), []
    acct = hexid(r)
    for i, t in enumerate(g.times(k, "days")):
        p = dict(base)
        if i and r.random() < .6: p["name"] = vary_name(r, base["name"])
        ids = g.new_ids(); ids["device"] = dev
        if r.random() < .5: ids["acct"] = acct
        rows.append(g.row(p, ids, t))
    return rows


def rt_shared_acct_slow(g, k):  # same payout account, applications spread over weeks, unrelated people
    r = g.r; acct, rows = hexid(r), []
    for t in np.sort(r.integers(0, WINDOW_MIN, k)):
        ids = g.new_ids(); ids["acct"] = acct
        rows.append(g.row(g.person(), ids, t))
    return rows


RT = {"exact_dupes": rt_exact_dupes, "family_fraud": rt_family_fraud, "sim_acct_swap": rt_sim_acct_swap,
      "twin_hub": rt_twin_hub, "shared_acct_slow": rt_shared_acct_slow}


def decoy_campaign(g, k):
    r = g.r; pin = g.pin(); t0 = int(r.integers(0, WINDOW_MIN - 200)); rows = []
    for i in range(k):
        p = g.person(); p["pin"] = pin
        rows.append(g.row(p, g.new_ids(), t0 + int(r.integers(0, 180))))
    return rows


def decoy_office(g, k):  # colleagues share one phone for a salary advance, days apart
    r = g.r; dev, pin, t0, rows = "d_" + hexid(r), g.pin(), int(r.integers(0, WINDOW_MIN - 6 * 1440)), []
    for i in range(k):
        p = g.person(); p["pin"] = pin
        ids = g.new_ids(); ids["device"] = dev
        rows.append(g.row(p, ids, t0 + int(r.integers(0, 6 * 1440))))
    return rows


def decoy_compound(g, k):  # large joint family compound: shared devices in overlapping pairs
    r = g.r; sur, pin, rows = g.lasts[int(r.integers(len(g.lasts)))], g.pin(), []
    devs = ["d_" + hexid(r) for _ in range(max(1, k // 3))]
    for i in range(k):
        p = g.person(surname=sur); p["pin"] = pin
        ids = g.new_ids(); ids["device"] = devs[int(r.integers(len(devs)))]
        rows.append(g.row(p, ids, g.uniform_t()))
    return rows


def make(seed, n_rt=6, n_decoy=4, base_frac=0.012):
    d = synth.generate(seed, ring_frac=base_frac, families=["mule_account"])
    rng = np.random.default_rng(seed + 77); g = Gen(rng, d["world"])
    apps, info = d["apps"].copy(), d["info"].copy()
    free = list(rng.permutation(info.index[(info.ring_id == "") & (info.decoy == "")]))
    rid = info.ring_id[info.ring_id != ""].nunique()
    plan = []
    for fam, fn in RT.items():
        for _ in range(n_rt // len(RT) + 1 if n_rt else 0):
            plan.append((fam, fn, int(rng.integers(3, 9)), True))
    for name, fn in (("campaign", decoy_campaign), ("office", decoy_office), ("compound", decoy_compound)):
        for _ in range(n_decoy):
            plan.append((name, fn, int(rng.integers(4, 11)), False))
    for fam, fn, k, is_ring in plan:
        rows = fn(g, k)
        if is_ring: rid += 1
        for rw in rows:
            ix = free.pop()
            apps.loc[ix, ["ts", "name", "dob", "pin_code", "device_id", "sim_hash", "payout_account_hash", "ifsc", "amount", "channel"]] = [
                (BASE + dt.timedelta(minutes=int(rw["t"]))).isoformat(timespec="seconds"), rw["name"], rw["dob"].isoformat(), rw["pin"],
                rw["device"], rw["sim"], rw["acct"], rw["ifsc"], rw["amount"], rw["channel"]]
            info.loc[ix, ["ring_id", "family", "decoy"]] = [f"R{rid}" if is_ring else "", fam if is_ring else "", "" if is_ring else fam]
    labels = info.loc[info.ring_id != "", ["application_id", "ring_id"]].reset_index(drop=True)
    return apps, labels, info


if __name__ == "__main__":
    pair, clu, cfg = pipeline.load_models(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
    rows, fam_rec, dec_fp = [], {}, {}
    for seed in range(6):
        apps, labels, info = make(31000 + seed)
        out = pipeline.score_frame(apps, pair, clu, cfg)
        m = metrics.score_dataset(out, labels, apps.application_id); rows.append(m)
        o = out.merge(info, on="application_id")
        flagged = o.ring_id_x != ""
        for fam, gdf in o[o.ring_id_y != ""].groupby("family"):
            fam_rec.setdefault(fam, []).append((gdf.fraud_score > 0.5).mean())
        for dn, gdf in o[o.decoy.isin(["campaign", "office", "compound"])].groupby("decoy"):
            dec_fp.setdefault(dn, []).append((gdf.fraud_score > 0.5).mean())
    print(pd.DataFrame(rows).mean().round(3).to_dict())
    print("share of members scored >0.5, per red-team family:", {k: round(float(np.mean(v)), 3) for k, v in fam_rec.items()})
    print("share of benign look-alikes scored >0.5:", {k: round(float(np.mean(v)), 3) for k, v in dec_fp.items()})
