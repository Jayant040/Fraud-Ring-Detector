"""Synthetic loan-application generator for PS-02.

Used for (1) training data, drawn from many randomised "worlds" so the detector does not memorise one generator,
and (2) my submitted test cases (tools/make_testcases.py).  Everything is invented; no personal data.

Seven attack families (every ring has at least one detectable link: an exact shared identifier or a near-duplicate
identity), plus benign look-alikes that share identifiers for innocent reasons.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

FIRST = """Aarav Aditya Ajay Akash Amit Anil Arjun Ashok Bikash Dipak Gaurav Hari Imran Irfan Jatin Kabir Karan Kunal Lalit
Manoj Mohit Nitin Pranav Prakash Rahul Rajesh Ramesh Rohit Sachin Sanjay Suresh Tarun Vijay Vikram Vivek Yash Zubair
Anjali Ankita Aparna Aarti Bhavna Chandni Deepa Divya Farah Fatima Gita Hema Indira Jyoti Kavya Kiran Lakshmi Madhu
Meena Mita Nandini Neha Nisha Pooja Priya Rupali Sana Sarita Seema Shreya Sneha Sunita Swati Tanvi Usha Varsha Zoya
Abhijit Bhaskar Biplab Debashis Dhruba Hemanta Jayanta Mridul Pranjal Rajib Sourav Utpal Mrinal Parag Dibyajyoti
Anwar Farhan Javed Mehboob Nasir Rashid Salman Tariq Rukhsar Shabana Nazia Ayesha Gurpreet Harjit Jaspreet Manpreet
Balaji Ganesh Karthik Murali Naveen Venkat Srinivas Padma Revathi Sunitha Vani""".split()

_LAST = """Das Sharma Nair Baruah Yadav Ghosh Khan Kalita Mishra Saikia Singh Patel Bora Reddy Gogoi Kumar Gupta Verma Jain
Iyer Menon Pillai Rao Naidu Chowdhury Sen Bose Dutta Roy Banerjee Mukherjee Chatterjee Borah Hazarika Medhi Sarma Deka
Phukan Dutta Thakur Pandey Tiwari Joshi Kapoor Malhotra Chopra Bhatia Ansari Qureshi Sheikh Siddiqui Hussain Ahmed
Rahman Begum Choudhury Barman Nath Sinha Prasad Jha Mandal Mahato Munda Oraon Lal Shetty Hegde Kamath Gowda Bhat
Naik Desai Patil Kulkarni Shinde Pawar Chavan Gill Dhillon Sandhu Bajwa Kaur Mehta Shah Trivedi Kaushik Rana""".split()
LAST = sorted(set(_LAST))

BANKS = ["SBIN", "HDFC", "ICIC", "UTIB", "PUNB", "IDIB", "BARB", "CNRB", "KKBK", "IOBA", "UBIN", "BKID", "YESB",
         "INDB", "FDRL", "UCBA", "CBIN", "MAHB", "ANDB", "ORBC"]
REGIONS = [11, 12, 22, 30, 40, 50, 56, 60, 70, 71, 72, 74, 78, 78, 78, 79, 80, 84, 85]
LADDER = [1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000, 30000, 50000]

FAMILIES = ["mule_account", "device_farm", "synthetic_identity", "chain", "agent_burst", "otp_relay", "mixed_tree",
            "duplicate_burst", "family_ring", "slow_mule", "rotating_swap"]
FAMILY_DESC = {
    "mule_account": "shared payout account (different people, phones and SIMs; one mule account; applied in a burst)",
    "device_farm": "device farm (one phone, fresh SIM and account per application; names and birth dates lightly altered)",
    "synthetic_identity": "synthetic identity (no shared identifier at all; one person re-applies with altered name and birth date)",
    "chain": "low-and-slow chain (each application shares one identifier with the previous one; the shared type rotates)",
    "agent_burst": "agent burst (one agent's phone submits unrelated-looking people in quick succession)",
    "otp_relay": "OTP relay (one SIM receives the verification codes for many applicants, each on their own phone)",
    "mixed_tree": "mixed tree (each new application attaches to an earlier one through a random shared identifier)",
    "duplicate_burst": "duplicate burst (one identity resubmitted again and again within minutes)",
    "family_ring": "fake household (shared surname, pin code and phone, applied in a tight burst)",
    "slow_mule": "slow mule account (one payout account, unrelated applicants spread over weeks)",
    "rotating_swap": "rotating swap (device, SIM and account are handed on to the next applicant in alternating pairs)",
}
WINDOW_MIN = 88 * 1440
BASE = dt.datetime(2026, 9, 14)


def hexid(rng, n=8):
    return rng.bytes(n).hex()


# --------------------------------------------------------------------------- world and helpers
def sample_world(rng):
    w = {}
    w["name_pool"] = str(rng.choice(["small", "medium", "large"], p=[.35, .35, .30]))
    w["pin_pool"] = int(rng.choice([10, 25, 80, 300, 1000]))
    w["pin_zipf"] = float(rng.uniform(0, 1.2))
    w["banks"] = int(rng.choice([6, 8, 12, 20]))
    w["amount_mode"] = str(rng.choice(["ladder", "free"], p=[.6, .4]))
    w["jan1"] = float(rng.choice([0, 0.02, 0.05]))
    p = rng.dirichlet([8, 1.5, 1.5])
    w["chan_p"] = [float(x) for x in p]  # android, ios, web
    w["rep_rate"] = float(rng.choice([0, .005, .015, .03]))
    w["fam_rate"] = float(rng.choice([0, .01, .03, .06]))
    w["joint_rate"] = float(rng.choice([0, .005, .015]))
    w["csc_hubs"] = int(rng.choice([0, 1, 2, 4, 8]))
    w["sim_recycle"] = int(rng.choice([0, 4, 12]))
    w["ifsc_consistent"] = bool(rng.random() < .5)
    w["cadence_p"] = float(rng.uniform(.25, .9))
    w["round_start_p"] = float(rng.uniform(.3, 1))
    w["name_var_p"] = float(rng.uniform(.55, .95))
    w["dob_var_p"] = float(rng.uniform(.4, .9))
    w["size_mean"] = float(rng.uniform(3.2, 7))
    w["hour_daytime"] = bool(rng.random() < .4)
    w["office"] = int(rng.choice([0, 0, 2, 5, 10]))
    w["campaign"] = int(rng.choice([0, 0, 2, 5]))
    w["compound"] = int(rng.choice([0, 0, 2, 4]))
    return w


def vary_name(rng, name):
    parts = name.split(" ", 1)
    f, l = (parts[0], parts[1]) if len(parts) == 2 else (parts[0], "")
    for _ in range(6):
        op = rng.choice(["dup", "del", "swap", "init_f", "init_l", "reorder", "vowel", "case"],
                        p=[.18, .18, .12, .14, .08, .08, .12, .10])
        use_last = bool(l) and rng.random() < .5
        tgt = l if use_last else f
        if op in ("dup", "del", "swap") and len(tgt) < 4:
            continue
        if op == "dup":
            i = int(rng.integers(0, len(tgt))); t2 = tgt[:i + 1] + tgt[i] + tgt[i + 1:]
        elif op == "del":
            i = int(rng.integers(1, len(tgt))); t2 = tgt[:i] + tgt[i + 1:]
        elif op == "swap":
            i = int(rng.integers(1, len(tgt) - 1)); c = list(tgt); c[i], c[i + 1] = c[i + 1], c[i]; t2 = "".join(c)
        elif op == "init_f":
            out = f"{f[0]}. {l}".strip(); t2 = None
        elif op == "init_l":
            if not l: continue
            out = f"{f} {l[0]}"; t2 = None
        elif op == "reorder":
            if not l: continue
            out = f"{l} {f}"; t2 = None
        elif op == "vowel":
            vs = [i for i, c in enumerate(f) if c in "aeiou"]
            if not vs: continue
            i = vs[int(rng.integers(len(vs)))]; c = "aeiou"[int(rng.integers(5))]
            out = f"{f[:i]}{c}{f[i + 1:]} {l}".strip(); t2 = None
        else:
            out = name.upper() if rng.random() < .5 else name.lower(); t2 = None
        if t2 is not None:
            out = f"{f} {t2}" if use_last else f"{t2} {l}".strip()
        if out != name:
            return out
    return name


def vary_dob(rng, d):
    """A plausible typo or manipulation of a birth date; always a valid adult date."""
    op = rng.choice(["p1", "m1", "digit", "swap", "year"], p=[.3, .2, .22, .18, .10])
    try:
        if op == "p1": out = d + dt.timedelta(days=1)
        elif op == "m1": out = d - dt.timedelta(days=1)
        elif op == "swap" and d.day <= 12 and d.day != d.month: out = dt.date(d.year, d.day, d.month)
        elif op == "year": out = dt.date(d.year + int(rng.choice([-1, 1])), d.month, d.day)
        else:
            s = list(d.isoformat())
            pos = int(rng.choice([3, 6, 9])); s[pos] = str(int(rng.integers(0, 10)))  # last year digit, month digit, day digit
            out = dt.date.fromisoformat("".join(s))
    except Exception:
        out = d + dt.timedelta(days=1)
    if not (dt.date(1960, 1, 1) <= out <= dt.date(2006, 12, 31)):
        out = d + dt.timedelta(days=1)
    return out


def adult(d, rng):
    """Applicants must be adults (born by 2005); shift any later date back by a few decades."""
    while d > dt.date(2005, 12, 31):
        d = d - dt.timedelta(days=int(rng.integers(16, 30)) * 365)
    return d


class Gen:
    def __init__(self, rng, w):
        self.r, self.w = rng, w
        nf = {"small": 20, "medium": 60, "large": len(FIRST)}[w["name_pool"]]
        nl = {"small": 15, "medium": 40, "large": len(LAST)}[w["name_pool"]]
        self.firsts = [str(x) for x in rng.choice(FIRST, nf, replace=False)]
        self.lasts = [str(x) for x in rng.choice(LAST, nl, replace=False)]
        pool = set()
        while len(pool) < w["pin_pool"]:
            pool.add(int(rng.choice(REGIONS)) * 10000 + int(rng.integers(1, 9999)))
        self.pins = sorted(pool)
        wt = 1.0 / (np.arange(len(self.pins)) + 1.0) ** w["pin_zipf"]
        self.pin_p = wt / wt.sum()
        self.banks = [str(x) for x in rng.choice(BANKS, w["banks"], replace=False)]

    def pin(self):
        return int(self.r.choice(self.pins, p=self.pin_p))

    def ifsc(self):
        return f"{self.banks[int(self.r.integers(len(self.banks)))]}0{int(self.r.integers(0, 10**6)):06d}"

    def amount(self):
        if self.w["amount_mode"] == "ladder":
            return int(self.r.choice(LADDER))
        return int(round(np.exp(self.r.uniform(np.log(1000), np.log(50000))) / 500) * 500)

    def channel(self):
        return str(self.r.choice(["android", "ios", "web"], p=self.w["chan_p"]))

    def person(self, surname=None):
        r = self.r
        first = self.firsts[int(r.integers(len(self.firsts)))]
        last = surname or self.lasts[int(r.integers(len(self.lasts)))]
        if r.random() < self.w["jan1"]:
            dob = dt.date(int(r.integers(1970, 2006)), 1, 1)
        else:
            dob = dt.date(1970, 1, 1) + dt.timedelta(days=int(r.integers(0, 36 * 365 + 9)))
        return {"name": f"{first} {last}", "first": first, "last": last, "dob": dob, "pin": self.pin()}

    def new_ids(self):
        r = self.r
        return {"device": "d_" + hexid(r), "sim": hexid(r), "acct": hexid(r), "ifsc": self.ifsc()}

    def row(self, p, ids, t, amount=None, channel=None):
        return {"name": p["name"], "dob": p["dob"], "pin": p["pin"], "device": ids["device"], "sim": ids["sim"],
                "acct": ids["acct"], "ifsc": ids["ifsc"], "amount": int(amount if amount is not None else self.amount()),
                "channel": channel or self.channel(), "t": int(t)}

    def times(self, k, scale="burst"):
        r, w = self.r, self.w
        if scale == "burst":
            if r.random() < w["cadence_p"]:
                offs = int(r.choice([5, 7, 11, 13, 15, 20, 25, 30, 37, 45, 60, 90, 120, 180])) * np.arange(k)
            else:
                offs = np.sort(r.integers(0, int(r.choice([60, 240, 720, 1440, 2880])), k))
        else:
            if r.random() < w["cadence_p"]:
                offs = int(r.choice([360, 720, 1440, 2160, 2880, 4320])) * np.arange(k)
            else:
                offs = np.sort(r.integers(0, int(r.choice([4320, 10080, 20160, 40320])), k))
        offs = np.asarray(offs, dtype=np.int64)
        if offs[-1] > WINDOW_MIN - 10:
            offs = (offs * (WINDOW_MIN - 10) // max(1, offs[-1])).astype(np.int64)
        start = int(r.integers(0, WINDOW_MIN - int(offs[-1]) - 1))
        if r.random() < w["round_start_p"]:
            start = start // 60 * 60
        return start + offs

    def uniform_t(self):
        r = self.r
        t = int(r.integers(0, WINDOW_MIN))
        if self.w["hour_daytime"]:
            t = t // 1440 * 1440 + int(np.clip(r.normal(14 * 60, 4 * 60), 0, 1439))
        return t

    def amount_habit(self):
        r = self.r
        m = r.choice(["free", "equal", "high"], p=[.6, .2, .2])
        a0 = self.amount()
        if m == "equal": return lambda: a0
        if m == "high": return lambda: int(r.choice([30000, 50000]))
        return lambda: self.amount()


# --------------------------------------------------------------------------- attack families
def ring_mule(g, k):
    r, w = g.r, g.w
    acct, ifsc0, amt = hexid(r), g.ifsc(), g.amount_habit()
    same_pin, pin0, same_sur = r.random() < .4, g.pin(), r.random() < .25
    sur0 = g.lasts[int(r.integers(len(g.lasts)))]
    rows = []
    for t in g.times(k):
        p = g.person(surname=sur0 if same_sur else None)
        if same_pin: p["pin"] = pin0
        ids = g.new_ids(); ids["acct"] = acct
        if w["ifsc_consistent"]: ids["ifsc"] = ifsc0
        rows.append(g.row(p, ids, t, amount=amt()))
    return rows


def _variant_identity(g, base):
    r, w = g.r, g.w
    p = dict(base)
    if r.random() < w["name_var_p"]: p["name"] = vary_name(r, base["name"])
    if r.random() < w["dob_var_p"]: p["dob"] = vary_dob(r, base["dob"])
    return p


def ring_device_farm(g, k):
    r, w = g.r, g.w
    base, dev, amt = g.person(), "d_" + hexid(r), g.amount_habit()
    chan = str(r.choice(["android", "android", "web"])) if r.random() < .5 else None
    same_pin = r.random() < .5
    rows = []
    for i, t in enumerate(g.times(k)):
        if i == 0: p = dict(base)
        elif r.random() < w["name_var_p"] + .05: p = _variant_identity(g, base)
        else: p = g.person()
        if not same_pin and i > 0: p["pin"] = g.pin()
        ids = g.new_ids(); ids["device"] = dev
        rows.append(g.row(p, ids, t, amount=amt(), channel=chan))
    return rows


def ring_synthetic(g, k):
    r, w = g.r, g.w
    base, amt, same_pin = g.person(), g.amount_habit(), r.random() < .7
    rows = []
    for i, t in enumerate(g.times(k, "days")):
        p = dict(base) if i == 0 else _variant_identity(g, base)
        if i > 0 and not same_pin: p["pin"] = g.pin()
        rows.append(g.row(p, g.new_ids(), t, amount=amt()))
    return rows


def ring_chain(g, k):
    r = g.r
    types = [str(r.choice(["device", "sim", "acct"])) for _ in range(k - 1)]
    if k >= 4 and len(set(types)) < 2: types[int(r.integers(len(types)))] = [x for x in ["device", "sim", "acct"] if x != types[0]][0]
    rows, prev_ids = [], None
    for i, t in enumerate(g.times(k, "days")):
        ids = g.new_ids()
        if i > 0: ids[types[i - 1]] = prev_ids[types[i - 1]]
        rows.append(g.row(g.person(), ids, t)); prev_ids = ids
    return rows


def ring_agent(g, k):
    r = g.r
    dev, amt = "d_" + hexid(r), g.amount_habit()
    pins = [g.pin() for _ in range(int(r.integers(1, 4)))]
    rows = []
    for t in g.times(k):
        p = g.person(); p["pin"] = pins[int(r.integers(len(pins)))]
        ids = g.new_ids(); ids["device"] = dev
        rows.append(g.row(p, ids, t, amount=amt(), channel="android" if r.random() < .8 else None))
    return rows


def ring_otp(g, k):
    r, w = g.r, g.w
    sim, base, amt = hexid(r), g.person(), g.amount_habit()
    linked = r.random() < .5
    rows = []
    for i, t in enumerate(g.times(k)):
        p = _variant_identity(g, base) if (linked and i > 0) else (dict(base) if i == 0 and linked else g.person())
        ids = g.new_ids(); ids["sim"] = sim
        rows.append(g.row(p, ids, t, amount=amt()))
    return rows


def ring_mixed(g, k):
    r = g.r
    rows, ids_list = [], []
    for i, t in enumerate(g.times(k, "days")):
        ids = g.new_ids()
        if i > 0:
            par = int(r.integers(0, i)); typ = str(r.choice(["device", "sim", "acct"]))
            ids[typ] = ids_list[par][typ]
        ids_list.append(ids)
        rows.append(g.row(g.person(), ids, t))
    return rows



def ring_dupes(g, k):
    r = g.r
    p, ids, t0, amt = g.person(), g.new_ids(), g.times(1, "burst")[0], g.amount()
    return [g.row(p, ids, t0 + i * int(r.integers(2, 25)), amount=amt) for i in range(k)]


def ring_family(g, k):
    """A ring dressed up as one household: shared surname, pin and phone, family-like ages, but a tight burst."""
    r = g.r
    sur, pin, dev = g.lasts[int(r.integers(len(g.lasts)))], g.pin(), "d_" + hexid(r)
    head = dt.date(1970, 1, 1) + dt.timedelta(days=int(r.integers(0, 20 * 365)))
    rows = []
    for t in g.times(k, "burst"):
        p = g.person(surname=sur); p["pin"] = pin
        p["dob"] = adult(head + dt.timedelta(days=int(r.integers(-10, 36)) * 365), r)
        ids = g.new_ids(); ids["device"] = dev
        rows.append(g.row(p, ids, t))
    return rows


def ring_slow_mule(g, k):
    r = g.r
    acct, rows = hexid(r), []
    for t in np.sort(r.integers(0, WINDOW_MIN, k)):
        ids = g.new_ids(); ids["acct"] = acct
        rows.append(g.row(g.person(), ids, int(t)))
    return rows


def ring_swap(g, k):
    rows, prev = [], None
    for i, t in enumerate(g.times(k, "days")):
        ids = g.new_ids()
        if prev:
            if i % 2 == 0: ids["device"] = prev["device"]
            if i % 2 == 1: ids["sim"] = prev["sim"]
            if i % 3 != 0: ids["acct"] = prev["acct"]
        prev = ids; rows.append(g.row(g.person(), ids, t))
    return rows


RING_FN = {"mule_account": ring_mule, "device_farm": ring_device_farm, "synthetic_identity": ring_synthetic,
           "chain": ring_chain, "agent_burst": ring_agent, "otp_relay": ring_otp, "mixed_tree": ring_mixed,
           "duplicate_burst": ring_dupes, "family_ring": ring_family, "slow_mule": ring_slow_mule, "rotating_swap": ring_swap}


# --------------------------------------------------------------------------- benign look-alikes
def benign_repeat(g):
    r = g.r
    p, ids = g.person(), g.new_ids()
    rows, t = [], g.uniform_t()
    for i in range(2 if r.random() < .8 else 3):
        q = dict(p)
        if i and r.random() < .15: q["name"] = vary_name(r, p["name"])
        ii = dict(ids)
        if i and r.random() < .15: ii["device"] = "d_" + hexid(r)
        if i and r.random() < .15: ii["sim"] = hexid(r)
        if i and r.random() < .10: ii["acct"] = hexid(r)
        rows.append(g.row(q, ii, min(t, WINDOW_MIN - 1)))
        t += int(r.integers(1440, 40 * 1440))
    return rows


def benign_family(g):
    r = g.r
    sur, pin, k = g.lasts[int(r.integers(len(g.lasts)))], g.pin(), int(r.integers(2, 5))
    dev = "d_" + hexid(r)
    head = dt.date(1970, 1, 1) + dt.timedelta(days=int(r.integers(0, 22 * 365)))
    joint = r.random() < .25
    acct0, t0, rows = hexid(r), g.uniform_t(), []
    firsts = list(r.choice(g.firsts, size=min(k, len(g.firsts)), replace=False))
    for i in range(k):
        p = g.person(surname=sur); p["first"] = str(firsts[i]); p["name"] = f"{firsts[i]} {sur}"; p["pin"] = pin
        gap = [0, int(r.integers(-8, 9)), int(r.integers(21, 36)), int(r.integers(-8, 9))][i]
        p["dob"] = adult(head + dt.timedelta(days=gap * 365 + int(r.integers(-200, 200))), r)
        ids = g.new_ids()
        if r.random() < .85: ids["device"] = dev
        if joint and i < 2: ids["acct"] = acct0
        rows.append(g.row(p, ids, min(WINDOW_MIN - 1, t0 + (0 if i == 0 else int(r.integers(1440, 30 * 1440))))))
    return rows


def benign_joint(g):
    r = g.r
    sur, pin, acct, t0 = g.lasts[int(r.integers(len(g.lasts)))], g.pin(), hexid(r), g.uniform_t()
    base = g.person(surname=sur); rows = []
    for i in range(2):
        p = g.person(surname=sur if r.random() < .7 else None); p["pin"] = pin
        p["dob"] = adult(base["dob"] + dt.timedelta(days=int(r.integers(-8 * 365, 8 * 365))), r)
        ids = g.new_ids(); ids["acct"] = acct
        rows.append(g.row(p, ids, min(WINDOW_MIN - 1, t0 + i * int(r.integers(60, 30 * 1440)))))
    return rows


def benign_csc(g):
    r = g.r
    m, dev = int(r.integers(4, 26)), "d_" + hexid(r)
    pins = [g.pin() for _ in range(int(r.integers(1, 4)))]
    span = int(r.integers(10, 80)) * 1440
    t0 = int(r.integers(0, WINDOW_MIN - span))
    rows = []
    for _ in range(m):
        p = g.person(); p["pin"] = pins[int(r.integers(len(pins)))]
        ids = g.new_ids(); ids["device"] = dev
        rows.append(g.row(p, ids, t0 + int(r.integers(0, span)), channel=str(r.choice(["android", "web"]))))
    return rows


def benign_sim_recycle(g):
    r = g.r
    sim, t0, rows = hexid(r), int(r.integers(0, WINDOW_MIN // 2)), []
    for i in range(2):
        ids = g.new_ids(); ids["sim"] = sim
        rows.append(g.row(g.person(), ids, t0 + i * int(r.integers(25 * 1440, 40 * 1440))))
    return rows



def benign_office(g):
    """Colleagues share one phone for a salary advance, a few days apart."""
    r = g.r
    k, dev, pin = int(r.integers(3, 9)), "d_" + hexid(r), g.pin()
    span = int(r.integers(2, 20)) * 1440
    t0 = int(r.integers(0, WINDOW_MIN - span)); rows = []
    for _ in range(k):
        p = g.person(); p["pin"] = pin
        ids = g.new_ids(); ids["device"] = dev
        rows.append(g.row(p, ids, t0 + int(r.integers(0, span))))
    return rows


def benign_campaign(g):
    """A promotion: unrelated people in one area apply within a couple of hours; nothing is shared."""
    r = g.r
    pin, t0, rows = g.pin(), int(r.integers(0, WINDOW_MIN - 200)), []
    for _ in range(int(r.integers(5, 13))):
        p = g.person(); p["pin"] = pin
        rows.append(g.row(p, g.new_ids(), t0 + int(r.integers(0, 180))))
    return rows


def benign_compound(g):
    """Large joint-family compound: relatives share a few phones, applications spread over weeks."""
    r = g.r
    sur, pin, rows, k = g.lasts[int(r.integers(len(g.lasts)))], g.pin(), [], int(r.integers(5, 11))
    devs = ["d_" + hexid(r) for _ in range(max(1, k // 3))]
    for _ in range(k):
        p = g.person(surname=sur); p["pin"] = pin
        ids = g.new_ids(); ids["device"] = devs[int(r.integers(len(devs)))]
        rows.append(g.row(p, ids, g.uniform_t()))
    return rows


# --------------------------------------------------------------------------- assembly
def _ring_sizes(rng, total, mean):
    sizes = []
    while sum(sizes) < total:
        k = int(np.clip(2 + rng.geometric(1.0 / max(1.2, mean - 1.0)) - 1, 2, 25))
        sizes.append(k)
    over = sum(sizes) - total
    if over > 0:
        sizes[-1] -= over
        if sizes[-1] < 2:
            sizes.pop()
            sizes[-1] += 0
    return sizes


def generate(seed, n=5000, families=None, ring_frac=None, world=None, min_rings=3):
    """Return dict(apps, labels, info, rings, world).  info is aligned with apps (ring_id, family, decoy)."""
    rng = np.random.default_rng(seed)
    w = dict(sample_world(rng)); w.update(world or {})
    g = Gen(rng, w)
    fams = list(families or FAMILIES)
    frac = ring_frac if ring_frac is not None else float(rng.uniform(.025, .095))
    target = int(round(n * frac))
    sizes = _ring_sizes(rng, target, w["size_mean"])
    while len(sizes) < min_rings: sizes.append(3)
    rows, rid = [], 0
    for k in sizes:
        fam = fams[int(rng.integers(len(fams)))]
        rid += 1
        for rw in RING_FN[fam](g, k):
            rw["ring"], rw["family"], rw["decoy"] = f"R{rid}", fam, ""
            rows.append(rw)
    n_ring = len(rows)
    B = n - n_ring
    dec = []
    dec += [benign_repeat] * int(round(B * w["rep_rate"] / 2.2))
    dec += [benign_family] * int(round(B * w["fam_rate"] / 2.8))
    dec += [benign_joint] * int(round(B * w["joint_rate"] / 2))
    dec += [benign_csc] * w["csc_hubs"]
    dec += [benign_sim_recycle] * w["sim_recycle"]
    dec += [benign_office] * w["office"] + [benign_campaign] * w["campaign"] + [benign_compound] * w["compound"]
    dec = [dec[i] for i in rng.permutation(len(dec))]
    used = 0
    for fn in dec:
        rr = fn(g)
        if used + len(rr) > 0.25 * B: break
        for rw in rr:
            rw["ring"], rw["family"], rw["decoy"] = "", "", fn.__name__.replace("benign_", "")
            rows.append(rw)
        used += len(rr)
    while len(rows) < n:
        p = g.person()
        rw = g.row(p, g.new_ids(), g.uniform_t())
        rw["ring"], rw["family"], rw["decoy"] = "", "", ""
        rows.append(rw)
    rows = rows[:n] if len(rows) > n else rows
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    ids_ = [f"A{i + 1:05d}" for i in range(len(rows))]
    apps = pd.DataFrame({
        "application_id": ids_,
        "ts": [(BASE + dt.timedelta(minutes=r_["t"])).isoformat(timespec="seconds") for r_ in rows],
        "name": [r_["name"] for r_ in rows], "dob": [r_["dob"].isoformat() for r_ in rows],
        "pin_code": [r_["pin"] for r_ in rows], "device_id": [r_["device"] for r_ in rows],
        "sim_hash": [r_["sim"] for r_ in rows], "payout_account_hash": [r_["acct"] for r_ in rows],
        "ifsc": [r_["ifsc"] for r_ in rows], "amount": [r_["amount"] for r_ in rows],
        "channel": [r_["channel"] for r_ in rows]})
    info = pd.DataFrame({"application_id": ids_, "ring_id": [r_["ring"] for r_ in rows],
                         "family": [r_["family"] for r_ in rows], "decoy": [r_["decoy"] for r_ in rows]})
    labels = info.loc[info.ring_id != "", ["application_id", "ring_id"]].reset_index(drop=True)
    # drop rings that ended up with <2 members after truncation (cannot happen for sizes>=2, but be safe)
    vc = labels.ring_id.value_counts()
    rings = info[info.ring_id != ""].drop_duplicates("ring_id").set_index("ring_id").family.to_dict()
    return {"apps": apps, "labels": labels, "info": info, "rings": rings, "world": w}
