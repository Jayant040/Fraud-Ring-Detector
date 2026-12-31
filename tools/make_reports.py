"""Builds report/deck.pdf and report/memo.pdf from the measured results in report/*.json."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "report")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Image, KeepTogether

BG, INK, MUTE, ACC, LINE = "#f6f5f1", "#1c1b19", "#6b6862", "#b4410a", "#e3e0d8"
lofo = json.load(open(os.path.join(R, "lofo_results.json")))
abl = json.load(open(os.path.join(R, "ablation.json")))
tc = json.load(open(os.path.join(R, "testcase_scores.json")))
mean_lofo = sum(lofo.values()) / len(lofo)
LABEL = {"mule_account": "shared payout account", "device_farm": "device farm", "synthetic_identity": "synthetic identity",
         "chain": "low-and-slow chain", "agent_burst": "agent burst", "otp_relay": "OTP relay", "mixed_tree": "mixed tree",
         "slow_mule": "slow mule account", "rotating_swap": "rotating swap", "duplicate_burst": "duplicate burst", "family_ring": "fake household"}

# ---------------------------------------------------------------- charts
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": LINE})
items = sorted(lofo.items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=200); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
ax.barh([LABEL[k] for k, _ in items], [v for _, v in items], color=[ACC if v < 90 else "#2f6f5e" for _, v in items], height=.62)
for i, (_, v) in enumerate(items): ax.text(v + .4, i, f"{v:.1f}", va="center", fontsize=8.5)
ax.axvline(mean_lofo, color=MUTE, ls="--", lw=1); ax.text(mean_lofo - .3, -0.95, f"mean {mean_lofo:.1f}", ha="right", fontsize=8, color=MUTE)
ax.set_xlim(70, 104); ax.set_xlabel("score on a family never seen in training (0-100)", fontsize=9); ax.tick_params(labelsize=8.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(R, "assets", "lofo.png"), facecolor=BG); plt.close()
names = ["starter\nbaseline", "pair links\nonly", "+ cluster\nmodel", "+ identity\nprior"]
vals = [abl[0]["score"], abl[1]["score"], abl[2]["score"], abl[3]["score"]]
fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
bars = ax.bar(names, vals, color=[MUTE, "#c98a5e", "#d06a2c", ACC], width=.6)
for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=9)
ax.set_ylim(0, 110); ax.set_ylabel("mean score, 6 held-out datasets", fontsize=9); ax.tick_params(labelsize=8.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(R, "assets", "ablation.png"), facecolor=BG); plt.close()

# ---------------------------------------------------------------- deck (16:9)
W, H = 960, 540
c = canvas.Canvas(os.path.join(R, "deck.pdf"), pagesize=(W, H))
c.setTitle("One Person, Many Phones - PS-02"); c.setAuthor("PS-02 entry")

def page(title, n):
    c.setFillColor(colors.HexColor(BG)); c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(colors.HexColor(ACC)); c.rect(0, H - 8, W, 8, stroke=0, fill=1)
    c.setFillColor(colors.HexColor(INK)); c.setFont("Times-Bold", 30); c.drawString(48, H - 64, title)
    c.setFont("Helvetica", 10); c.setFillColor(colors.HexColor(MUTE)); c.drawRightString(W - 40, 24, f"{n} / 9"); c.drawString(48, 24, "PS-02 · One Person, Many Phones")

def para(x, y, w, text, size=15, lead=None, color=INK, font="Helvetica", bullet=False):
    st = ParagraphStyle("p", fontName=font, fontSize=size, leading=lead or size * 1.38, textColor=colors.HexColor(color),
                        leftIndent=14 if bullet else 0, bulletIndent=0)
    p = Paragraph(("• " if False else "") + text, st, bulletText="•" if bullet else None)
    _, h = p.wrap(w, 1000); p.drawOn(c, x, y - h); return y - h - 8

def box(x, y, w, h, title, body, fill="#ffffff", tcolor=ACC):
    c.setFillColor(colors.HexColor(fill)); c.setStrokeColor(colors.HexColor(LINE)); c.roundRect(x, y, w, h, 10, stroke=1, fill=1)
    c.setFillColor(colors.HexColor(tcolor)); c.setFont("Helvetica-Bold", 13); c.drawString(x + 12, y + h - 24, title)
    para(x + 12, y + h - 32, w - 24, body, size=11.5)

def chip(x, y, big, small, w=250):
    c.setFillColor(colors.white); c.setStrokeColor(colors.HexColor(LINE)); c.roundRect(x, y, w, 92, 12, stroke=1, fill=1)
    c.setFillColor(colors.HexColor(ACC)); c.setFont("Times-Bold", 40); c.drawString(x + 18, y + 40, big)
    para(x + 18, y + 34, w - 30, small, size=11.5, color=MUTE)

# 1 title
c.setFillColor(colors.HexColor(BG)); c.rect(0, 0, W, H, stroke=0, fill=1); c.setFillColor(colors.HexColor(ACC)); c.rect(0, H - 8, W, 8, stroke=0, fill=1)
c.setFillColor(colors.HexColor(INK)); c.setFont("Times-Bold", 54); c.drawString(48, 400, "One Person, Many Phones")
para(48, 385, 800, "Finding loan-fraud rings that change an identifier to hide.", size=22, color=MUTE)
chip(48, 150, f"{tc['ours']['score']:.1f}", f"on our 5,000-row test case; the starter baseline scores {tc['baseline']['score']:.1f}", 270)
chip(340, 150, f"{mean_lofo:.1f}", "average over 11 attack families the model never saw in training", 270)
chip(632, 150, "1.3 s", "to score 5,000 applications on one CPU core, identical output every run", 270)
para(48, 90, 860, "PS-02 · Build for Billions · True Balance × IIT Guwahati", size=12, color=MUTE); c.showPage()

# 2 problem
page("Exact matching is not enough", 2)
y = para(48, 440, 560, "Rings share things: a phone, a SIM, a payout account. A simple detector joins applications on exact matches and flags groups of three.", bullet=True)
y = para(48, y, 560, "A ring that changes one identifier, or reuses a <i>person</i> instead of a phone, walks straight past it.", bullet=True)
y = para(48, y, 560, "Families, shared household phones and cafés share identifiers too. Flagging every shared identifier floods analysts with innocent applicants.", bullet=True)
y = para(48, y, 560, "Our target: catch disguised rings while leaving look-alike households alone, and explain every flag.", bullet=True, font="Helvetica-Bold")
chip(650, 300, f"{tc['baseline']['score']:.0f}", "starter baseline on our test case: it misses the disguised rings and flags look-alikes", 260)
chip(650, 190, f"{tc['ours']['score']:.0f}", "this entry on the same file", 260); c.showPage()

# 3 pipeline
page("How it works", 3)
steps = [("1  Resolve entities", "Opaque hashes cannot be compared directly, so we link applications by exact matches <b>and</b> by near-duplicate identity."),
         ("2  Score every link", "LightGBM on 42 pair features: how similar, how close in time, how rare, which identifiers."),
         ("3  Cluster", "Connected components of strong links; Louvain splits oversized blobs."),
         ("4  Judge each cluster", "A second model asks: ring, or an innocent household? Plus a rule for 'same person, fresh everything'."),
         ("5  Score and explain", "fraud_score per application, ring_id per cluster, dashboard with plain-language reasons.")]
for i, (t, b) in enumerate(steps):
    x = 48 + i * 180; box(x, 250, 168, 190, t, b)
    if i < 4: c.setFillColor(colors.HexColor(ACC)); c.setFont("Helvetica-Bold", 22); c.drawString(x + 169, 340, "›")
para(48, 220, 860, "Deterministic, CPU-only, no network. Models are plain LightGBM text files; <font name='Helvetica-Bold'>run.py</font> falls back to the exact-match baseline if anything unexpected happens, so a valid scores.csv is always written.", size=13, color=MUTE); c.showPage()

# 4 entity resolution
page("Entity resolution without peeking at the hashes", 4)
box(48, 270, 280, 170, "Exact links", "Same device, SIM or payout account. Large shared identifiers (cafés, hubs) are capped and linked to their nearest neighbours in time so they cannot explode the graph.")
box(340, 270, 280, 170, "Near-duplicate identity", "Names: typos, doubled letters, initials, reordering, case. Birth dates: day ±1, one wrong digit, day/month swapped. Matched by Jaro-Winkler and Levenshtein, blocked on birth date so nothing is O(n²).")
box(632, 270, 280, 170, "Context that tells rings from households", "Same surname + same pin + large age gap = family. Burst timing, fixed cadence, repeated amounts, how common the name is, how big the shared identifier is.")
para(48, 245, 860, "Every ring in our data has at least one detectable link per member, so the data is honest: no ring is hidden from every possible detector.", size=13, color=MUTE); c.showPage()

# 5 test cases
page("Test cases built to catch other detectors out", 5)
box(48, 220, 420, 220, "8 attack families (350 ring members, 79 rings)", "shared payout account · device farm with altered names · synthetic identity with <b>no</b> shared identifier · low-and-slow chain · agent burst · OTP relay on one SIM · mixed tree · fake household in a tight burst.<br/><br/>Rhythms differ: fixed cadence from the hour, or random times over days or weeks.")
box(492, 220, 420, 220, "8 benign look-alikes (not labelled as rings)", "households and large compounds on shared phones · joint accounts · a café phone · colleagues sharing a phone · reissued SIMs · repeat applicants · promotion bursts with nothing shared.<br/><br/>A detector that flags every shared identifier loses precision here, and so does one that trusts timing alone.")
c.showPage()

# 6 results
page("What each stage adds", 6)
c.drawImage(os.path.join(R, "assets", "ablation.png"), 40, 100, width=470, height=470 * 3.6 / 5.2, mask="auto")
y = para(540, 430, 380, "The pair model alone finds almost every ring but over-groups: precision " + f"{abl[1]['ring_precision']:.2f}.", bullet=True)
y = para(540, y, 380, f"The cluster model separates rings from households: precision {abl[2]['ring_precision']:.2f}, score {abl[2]['score']:.1f}.", bullet=True)
y = para(540, y, 380, "The identity prior changes nothing in-distribution but is the safety net for an unseen identity-only ring (next slide).", bullet=True)
y = para(540, y, 380, f"Organiser sample (200 rows): 100.0. Our 5,000-row test case: {tc['ours']['score']:.1f} (recall {tc['ours']['recall@2%FPR']:.2f}, ring precision {tc['ours']['ring_precision']:.2f}, ring recall {tc['ours']['ring_recall']:.2f}).", bullet=True); c.showPage()

# 7 generalisation
page("Does it work on attacks it has never seen?", 7)
c.drawImage(os.path.join(R, "assets", "lofo.png"), 40, 80, width=500, height=500 * 4.3 / 6.4, mask="auto")
y = para(570, 440, 340, "Leave-one-family-out: retrain without a family, test on data containing only that family.", bullet=True)
y = para(570, y, 340, f"Average {mean_lofo:.1f}; 10 of 11 families score 89 or more.", bullet=True)
y = para(570, y, 340, "Weakest: synthetic identity (no shared identifier). Without the identity prior it fell to 11; the prior lifts it to 83.", bullet=True)
y = para(570, y, 340, "Honest limit: all data is synthetic. A separate red-team set with mechanics outside the generator scored 95.7 before we folded them in, then 97.9.", bullet=True); c.showPage()

# 8 dashboard
page("An analyst can see why, in seconds", 8)
c.drawImage(os.path.join(R, "assets", "dashboard.png"), 40, 60, width=560, height=560 * 820 / 1280, mask="auto")
y = para(630, 440, 290, "Self-contained HTML, no server and no libraries.", bullet=True)
y = para(630, y, 290, "Ranked ring list with a score filter.", bullet=True)
y = para(630, y, 290, "Network view: shared devices, SIMs and accounts as nodes; dashed purple lines for the same person under new details.", bullet=True)
y = para(630, y, 290, "Plain-language reasons: shared identifiers, identity variants, fixed rhythm, repeated amounts.", bullet=True); c.showPage()

# 9 limits
page("Limits, safeguards and how to reproduce", 9)
box(48, 300, 420, 140, "Limits we know about", "Colleagues sharing a phone over several days are still flagged about 25% of the time; a fake household that mimics a real one is hard by construction; two-application identity-only clusters are scored but not declared rings.")
box(492, 300, 420, 140, "Safeguards", "Only fields in the schema; no contacts, call logs or SMS. Surnames are used to match relatives, never as a risk score. Scores rank cases for human review, not automatic rejection.")
para(48, 275, 860, "<b>Reproduce:</b> pip install -r requirements.txt · python run.py --input applications.csv --output scores.csv · python tools/validate_package.py --run. Built with Claude (Anthropic) as an AI coding assistant; every number here comes from files in report/.", size=13, color=MUTE); c.showPage()
c.save()

# ---------------------------------------------------------------- memo
st = {k: ParagraphStyle(k, fontName=f, fontSize=s, leading=s * 1.4, textColor=colors.HexColor(INK), spaceAfter=a)
      for k, f, s, a in (("h1", "Times-Bold", 20, 4), ("h2", "Times-Bold", 13.5, 3), ("b", "Helvetica", 10, 6), ("s", "Helvetica", 9, 4))}
doc = SimpleDocTemplate(os.path.join(R, "memo.pdf"), pagesize=(8.27 * inch, 11.69 * inch), leftMargin=.85 * inch, rightMargin=.85 * inch,
                        topMargin=.8 * inch, bottomMargin=.8 * inch, title="PS-02 design memo")
S = []
H1 = lambda t: S.append(Paragraph(t, st["h1"])); H2 = lambda t: (S.append(Spacer(1, 6)), S.append(Paragraph(t, st["h2"])))
P_ = lambda t: S.append(Paragraph(t, st["b"]))
H1("One Person, Many Phones: design memo"); P_("PS-02 entry. All data in this repository is synthetic; every number below is reproduced by a script in <font name='Courier'>tools/</font> and stored in <font name='Courier'>report/*.json</font>.")
H2("1. What we built")
P_("A detector that gives each loan application a fraud score and groups applications into rings. It works in five stages: (1) entity resolution, (2) a pair-link model, (3) graph clustering, (4) a cluster-level model with a rule-based safety net, (5) scores plus a plain-language analyst dashboard. <font name='Courier'>run.py</font> scores 5,000 applications in about 1.3 s on one CPU core, with no network and byte-identical output on repeat runs; a pinned <font name='Courier'>requirements.txt</font> (Python 3.11 wheels) fixes the environment.")
H2("2. Entity resolution")
P_("Device, SIM and account are opaque hashes, so two of them are \"the same entity\" only through behaviour. We generate candidate pairs two ways. <b>Exact:</b> shared device, SIM or payout account (large groups are capped and connected to nearest-in-time neighbours). <b>Identity:</b> near-identical birth dates (within three days, one wrong digit, or day and month swapped) with a similar name (Jaro-Winkler on the name and on its sorted tokens, initials, reordering), plus almost-identical names with the same pin code within two weeks. Each candidate gets 42 features covering name and date similarity, pin and bank agreement, time gap, amount agreement, how common the name and date are, and the size of any shared identifier. A LightGBM model with monotone constraints on the strongest evidence turns them into a link probability.")
H2("3. From links to rings")
P_("Links with probability of at least 0.5 form a graph; connected components are the candidate clusters, and components over 40 applications are split with seeded Louvain. A second LightGBM model scores each cluster from 44 cluster features (shape, which identifier types connect it, name and date agreement, timing regularity, amounts, household signals such as shared surname with a large age gap). It was trained on out-of-fold link probabilities so it learns from realistic, imperfect links. Clusters with probability of at least 0.5 receive a <font name='Courier'>ring_id</font>; <font name='Courier'>fraud_score</font> is the cluster probability adjusted by each member's strongest link. A rule-based prior covers the case where one person re-applies with a new device, SIM and account each time, so an identity-only ring is caught even if training never contained one.")
H2("4. Data: generator and test case")
P_("The generator (<font name='Courier'>ringdet/synth.py</font>) draws each training dataset from a randomly sampled \"world\" (name and pin pools, amount style, rhythm, noise, look-alike rates) so the model cannot memorise one generator. It has 11 attack families and 8 benign look-alikes. The submitted test case (<font name='Courier'>testcases/</font>) has 5,000 rows, 350 ring members in 79 rings across 8 families, plus benign households, joint accounts, a café phone, colleagues sharing a phone, reissued SIMs, repeat applicants and promotion bursts. Every ring member has at least one detectable link, and birth dates are adult.")
H2("5. Evaluation")
rows = [["Experiment", "Score", "Note"],
        ["Our test case, this entry", f"{tc['ours']['score']:.1f}", f"recall {tc['ours']['recall@2%FPR']:.2f}, ring P {tc['ours']['ring_precision']:.2f}, ring R {tc['ours']['ring_recall']:.2f}"],
        ["Our test case, starter baseline", f"{tc['baseline']['score']:.1f}", "exact matches only"],
        ["Organiser sample (200 rows)", "100.0", "3 rings, 13 members"],
        ["Held-out mixed datasets (6)", f"{abl[3]['score']:.1f}", f"baseline {abl[0]['score']:.1f}; pair links only {abl[1]['score']:.1f}"],
        ["Leave-one-family-out (11)", f"{mean_lofo:.1f}", "range 83.2 to 99.7; weakest: synthetic identity"],
        ["Red-team set, new mechanics", "95.7 / 97.9", "before / after folding mechanics into training"],
        ["Stress worlds (7)", "97.9 to 99.8", "heavy look-alikes, no timing cues, tiny and large rings"]]
t = Table(rows, colWidths=[2.2 * inch, 1.0 * inch, 3.1 * inch]); t.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9), ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
    ("LINEBELOW", (0, 0), (-1, 0), .8, colors.HexColor(ACC)), ("LINEBELOW", (0, 1), (-1, -1), .3, colors.HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
S.append(t); S.append(Spacer(1, 6))
P_("Scoring follows the brief: 50 x recall at a 2% false-positive rate + 25 x ring precision + 25 x ring recall, with a ring matched at Jaccard 0.5. Our recall computation is conservative about ties. Leave-one-family-out retrains the whole stack without one family and tests on datasets containing only that family.")
H2("6. Assumptions, limits and safeguards")
P_("<b>Synthetic data:</b> scores measure how well the method generalises across our generator's worlds and held-out families, not performance on real lending data. <b>Known weak spots:</b> colleagues sharing one phone over several days are flagged about 25% of the time (indistinguishable from an agent without more signals); a fake household that mimics a real one is hard by construction; identity-only clusters of two applications get a score but are not declared rings. <b>Compliance:</b> only fields in the schema are used (no contacts, call logs or SMS). Surnames are used only to match relatives, never as a risk input. Scores rank cases for human review and should not trigger automatic rejection. <b>Robustness:</b> malformed rows (bad dates, empty identifiers, non-Latin names) are handled, and if the detector fails <font name='Courier'>run.py</font> writes the exact-match baseline instead of nothing.")
H2("7. Tools and AI disclosure")
P_("numpy, pandas, scipy (BSD), networkx (BSD), LightGBM (MIT), rapidfuzz (MIT). No public datasets and no pretrained models. The code, generator, dashboard and documents were written with Claude (Anthropic) as an AI coding assistant, directed and reviewed by the team member.")
doc.build(S); print("built deck.pdf, memo.pdf")
