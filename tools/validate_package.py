"""copy of the brief's validity rules for a test set, plus an output-file check."""
import os, re, sys
import pandas as pd

def check_testset(folder):
    a = pd.read_csv(os.path.join(folder, "applications.csv"), dtype=str, keep_default_na=False)
    l = pd.read_csv(os.path.join(folder, "labels.csv"), dtype=str)
    readme = open(os.path.join(folder, "README.md"), encoding="utf-8").read()
    errs = []
    cols = "application_id,ts,name,dob,pin_code,device_id,sim_hash,payout_account_hash,ifsc,amount,channel".split(",")
    if list(a.columns) != cols: errs.append("columns")
    if len(a) != 5000: errs.append(f"rows {len(a)}")
    if not a.application_id.is_unique or not a.application_id.str.fullmatch(r"[A-Za-z0-9_-]{1,40}").all(): errs.append("ids")
    ts = pd.to_datetime(a.ts, errors="coerce")
    if ts.isna().any() or (ts.max() - ts.min()).days > 90: errs.append("ts window")
    if pd.to_datetime(a.dob, errors="coerce").isna().any(): errs.append("dob")
    if not a.pin_code.str.fullmatch(r"[1-9][0-9]{5}").all(): errs.append("pin")
    for c in ("device_id", "sim_hash", "payout_account_hash"):
        if (a[c].str.len() == 0).any(): errs.append(c + " empty")
    if not a.ifsc.str.fullmatch(r"[A-Za-z]{4}0[A-Za-z0-9]{6}").all(): errs.append("ifsc")
    amt = pd.to_numeric(a.amount, errors="coerce")
    if amt.isna().any() or amt.min() < 1000 or amt.max() > 50000: errs.append("amount")
    if not a.channel.isin(["android", "ios", "web"]).all(): errs.append("channel")
    if not l.application_id.isin(a.application_id).all(): errs.append("labels not in applications")
    if l.application_id.duplicated().any(): errs.append("duplicate label rows")
    frac = len(l) / len(a)
    if not (0.02 <= frac <= 0.10): errs.append(f"ring member share {frac:.3f}")
    if l.ring_id.nunique() < 3: errs.append("fewer than 3 rings")
    fams = [x for x in readme.splitlines() if x.startswith("Attack family:")]
    if len(fams) < 2: errs.append("fewer than 2 Attack family lines")
    if len(readme.split()) > 300: errs.append(f"README {len(readme.split())} words (>300)")
    return errs, dict(rows=len(a), ring_members=len(l), rings=l.ring_id.nunique(), share=round(frac, 4), families=len(fams), words=len(readme.split()))

def check_output(inp, out):
    a = pd.read_csv(inp, dtype=str, keep_default_na=False); s = pd.read_csv(out, dtype=str, keep_default_na=False)
    errs = []
    if list(s.columns) != ["application_id", "fraud_score", "ring_id"]: errs.append("output columns")
    if list(s.application_id) != list(a.application_id): errs.append("output rows differ from input")
    f = pd.to_numeric(s.fraud_score, errors="coerce")
    if f.isna().any() or f.min() < 0 or f.max() > 1: errs.append("fraud_score range")
    return errs

if __name__ == "__main__":
    import hashlib, subprocess, tempfile, time
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    e, info = check_testset(os.path.join(root, "testcases")); print("testcases:", info, "ERRORS" if e else "VALID", e)
    if "--run" in sys.argv:
        inp = os.path.join(root, "testcases", "applications.csv"); outs = []
        for k in range(2):
            out = os.path.join(tempfile.gettempdir(), f"ps02_scores_{k}.csv"); t = time.time()
            subprocess.run([sys.executable, os.path.join(root, "run.py"), "--input", inp, "--output", out], check=True)
            print(f"run {k + 1}: {time.time() - t:.1f}s", check_output(inp, out) or "output OK"); outs.append(out)
        print("deterministic:", hashlib.md5(open(outs[0], "rb").read()).digest() == hashlib.md5(open(outs[1], "rb").read()).digest())
        sys.path.insert(0, root)
        from ringdet import metrics
        a = pd.read_csv(inp); l = pd.read_csv(os.path.join(root, "testcases", "labels.csv")); s = pd.read_csv(outs[0]).fillna("")
        print("score on our test case:", {k: round(v, 3) for k, v in metrics.score_dataset(s, l, a.application_id).items()})
