#Bob THe Builder

Team ID: TB-105

Scores each loan application for fraud and groups applications that belong to the same ring, including rings that
change an identifier to hide. 

## How to run

```bash
pip install -r requirements.txt            # Python 3.11 wheels, all versions pinned
python run.py --input applications.csv --output scores.csv
python tools/validate_package.py --run     # validates our test set, runs run.py twice, checks output, determinism, score
python tools/build_dashboard.py --input testcases/applications.csv --labels testcases/labels.csv   # -> dashboard/dashboard.html
```

## What we built

**Pipeline** (`ringdet/`): 
1. **Entity resolution** (`features.py`). Device, SIM and payout account are opaque hashes, so we link applications two ways: exact matches, and near-duplicate identity (similar name with a matching birth date, or almost the same name with the same pin code within two weeks). Names tolerate typos, doubled letters, initials, reordering and case; birth dates tolerate day ±1, one wrong digit and day/month swaps. Blocking keeps this far below O(n²).
2. **Pair-link model.** LightGBM on 42 pair features (similarity, time gap, amount, pin/bank agreement, how common the name and date are, size of any shared identifier) with monotone constraints on the strongest evidence.
3. **Graph clustering** (`graphs.py`). Components of links with p ≥ 0.5; components over 40 applications are split with seeded Louvain.
4. **Cluster model.** A second LightGBM on 44 cluster features (shape, identifier types connecting the cluster, name/date agreement, timing rhythm, amounts, household signals) decides ring versus innocent look-alike. It is trained on out-of-fold link probabilities. A rule-based prior ("same person, new device, SIM and account within days") is a safety net for identity-only rings.
5. **Scores** (`pipeline.py`). `fraud_score` is the cluster probability adjusted by each member's strongest link; `ring_id` is set for clusters with probability ≥ 0.5 and numbered by risk (`G001` is the highest-scoring ring, then `G002`, and so on).

`run.py` is wrapped so that any unexpected failure writes the exact-match baseline rather than no file.

**Data** (`ringdet/synth.py`, `tools/make_testcases.py`). A generator with 11 attack families and 8 benign look-alikes, drawn from randomised "worlds" so the model cannot memorise one generator. Our submitted test case (`testcases/`) has 5,000 rows, 350 ring members, 79 rings, 8 attack families and benign households, joint accounts, a café phone, colleagues sharing a phone, reissued SIMs, repeat applicants and promotion bursts. Every ring member has at least one detectable link.

**Dashboard** (`dashboard/dashboard.html`, built by `tools/build_dashboard.py`). One self-contained HTML file: ranked rings, a network view (shared device/SIM/account, dashed lines for "same person, new details") and plain-language reasons.

## Results (all synthetic data; see `report/memo.pdf` for method and caveats)

| Experiment | Score |
| --- | --- |
| My test case, this entry / starter baseline | **98.7** / 50.9 |
| Organiser sample (200 rows) | 100.0 |
| 6 held-out mixed datasets: baseline / pair links only / full system | 64.8 / 96.7 / **99.2** |
| Leave-one-family-out, 11 families never seen in training (mean, range) | **94.6** (83.2 to 99.7) |
| Red-team set with mechanics outside the generator (before / after folding in) | 95.7 / 97.9 |

Known weak spots: colleagues sharing one phone over several days are flagged about 25% of the time; a fake household
that mimics a real one is hard by construction; two-application identity-only clusters are scored but not declared rings.

## Repository layout

```
run.py                      entry point
ringdet/                    synth.py  features.py  graphs.py  pipeline.py  metrics.py
models/                     pair_model.txt  cluster_model.txt  config.json   (LightGBM text files)
testcases/                  applications.csv  labels.csv  README.md
tools/                      train.py  make_testcases.py  validate_package.py  stress.py  redteam.py  ablate.py  build_dashboard.py  make_reports.py
dashboard/dashboard.html    analyst dashboard for testcases/
report/                     memo.pdf  deck.pdf  video_script.md  lofo_results.json  ablation.json  testcase_scores.json
summary.md
```

Reproduce training: `python tools/train.py cache && python tools/train.py final` (set `N_POOL=110`); leave-one-family-out:
`python tools/train.py lofo <family>`. Reports: `pip install -r requirements-dev.txt && python tools/make_reports.py`.

## Data, models and tools used

| Item | Use | Licence |

| numpy, pandas, scipy · https://numpy.org · https://pandas.pydata.org · https://scipy.org | arrays, tables, graph components | BSD-3 |
| networkx · https://networkx.org | Louvain community detection | BSD-3 |
| LightGBM · https://github.com/microsoft/LightGBM | pair and cluster models | MIT |
| rapidfuzz · https://github.com/rapidfuzz/RapidFuzz | Jaro-Winkler and Levenshtein similarity | MIT |
| matplotlib, reportlab (reports only) | charts and PDFs | PSF-style / BSD |

No public datasets and no pretrained models: every application in this repository is generated by my own code.
The brief's suggested references (PaySim, AMLSim, Sparkov, Elliptic, Faker) were read for ideas only; no code or data was copied.

