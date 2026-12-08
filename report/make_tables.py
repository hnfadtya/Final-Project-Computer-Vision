"""Generate LaTeX table bodies for the IEEE report directly from metrics.csv.

Usage: python report/make_tables.py path/to/metrics.csv
Writes report/tables/*.tex (included by report_ieee.tex), so every number in the report comes from the CSV.
"""
import os
import sys

import pandas as pd

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
EXPS = ["E1", "E2", "E3", "E4"]
CONDS = ["bersih", "gelap_ringan", "gelap_sedang", "blur_ringan", "blur_sedang", "rotasi_ringan", "rotasi_sedang"]
SEEDS = [11, 22, 33]
N_TRAIN = {"E1": 250, "E2": 250, "E3": 1000, "E4": 1000}
AUG = {"E1": "--", "E2": "blur+rot", "E3": "--", "E4": "blur+rot"}

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
os.makedirs(out_dir, exist_ok=True)
m = pd.read_csv(sys.argv[1])
assert len(m) == 84


def pm(s):
    """mean ± sample std (ddof=1) in percent."""
    return f"{100 * s.mean():.2f} $\\pm$ {100 * s.std(ddof=1):.2f}"


def num(x):
    return f"{x:.2f}".replace("-", "$-$")


# Table: clean results E1–E4 (+ per-seed macro-F1)
rows = []
for e in EXPS:
    g = m[(m.experiment_id == e) & (m.test_condition == "bersih")].set_index("seed").loc[SEEDS]
    per_seed = " / ".join(f"{100 * v:.2f}" for v in g.macro_f1)
    rows.append(f"{e} & {N_TRAIN[e]} & {AUG[e]} & " + " & ".join(pm(g[c]) for c in METRICS) + f" & {per_seed} \\\\")
open(os.path.join(out_dir, "tab_clean.tex"), "w").write("\n".join(rows) + "\n\\bottomrule\n")

# Table: macro-F1 on seven conditions + ΔF1
rows = []
for e in EXPS:
    cells = [pm(m[(m.experiment_id == e) & (m.test_condition == c)].macro_f1) for c in CONDS]
    rows.append(f"{e} & " + " & ".join(cells) + " \\\\")
rows.append("\\midrule")
rows.append("\\multicolumn{8}{l}{\\textit{$\\Delta$F1 = F1$_\\mathrm{bersih}$ $-$ F1$_\\mathrm{terganggu}$ (pp), per seed lalu mean $\\pm$ std}} \\\\")
clean = m[m.test_condition == "bersih"].set_index(["experiment_id", "seed"]).macro_f1
for e in EXPS:
    cells = ["--"]
    for c in CONDS[1:]:
        d = m[(m.experiment_id == e) & (m.test_condition == c)].set_index("seed").macro_f1
        delta = pd.Series([clean[(e, s)] - d[s] for s in SEEDS])
        cells.append(pm(delta))
    rows.append(f"{e} & " + " & ".join(cells) + " \\\\")
open(os.path.join(out_dir, "tab_conditions.tex"), "w").write("\n".join(rows) + "\n\\bottomrule\n")

# Table: paired differences and direction consistency over seeds
COMPS = [("E3", "E1", "Data (tanpa aug)"), ("E4", "E2", "Data (dengan aug)"),
         ("E2", "E1", "Aug @250"), ("E4", "E3", "Aug @1000")]
f1 = m.pivot_table(index=["test_condition", "seed"], columns="experiment_id", values="macro_f1")
rows = []
for a, b, desc in COMPS:
    cells = []
    for c in CONDS:
        d = (f1.loc[c][a] - f1.loc[c][b]).loc[SEEDS] * 100
        k = int((d > 0).sum())
        cells.append(f"{num(d.mean())} ({k}/3)")
    rows.append(f"{a}$-${b} & {desc} & " + " & ".join(cells) + " \\\\")
open(os.path.join(out_dir, "tab_consistency.tex"), "w").write("\n".join(rows) + "\n\\bottomrule\n")

print("tables written to", out_dir)
