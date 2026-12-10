#!/usr/bin/env python3
"""Applies the results to published benchmark figures, runs the ordering simulation and draws the figures.

Published inputs (typed in from the papers, nothing is downloaded):
  Firouzi, Ghafari, Ebrahimi, arXiv 2409.06561, Table 3: ChatGPT on CryptoAPI-Bench, three runs per case.
  Afrose, Xiao, Rahaman, Miller, Yao, arXiv 2112.04037, Table 4: four static tools, 181 cases (144 insecure)."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); FIG = os.path.join(HERE, "..", "figures")
os.makedirs(DATA, exist_ok=True); os.makedirs(FIG, exist_ok=True)
out = {}

# --- exact (Clopper-Pearson) confidence interval --------------------------------------------------------------
def binom_cdf(k, n, p):
    if p <= 0: return 1.0
    if p >= 1: return 1.0 if k >= n else 0.0
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)) for j in range(k + 1))
def solve(fun, target):          # fun decreasing in p
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fun(mid) > target else (lo, mid)
    return (lo + hi) / 2
def cp(k, n, alpha=0.05):
    low = 0.0 if k == 0 else solve(lambda p: binom_cdf(k - 1, n, p), 1 - alpha / 2)
    high = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p), alpha / 2)
    return low, high

def precision(pi, s, f): return pi * s / (pi * s + (1 - pi) * f)

# --- A. what benchmark precision means at other prevalences ---------------------------------------------------
POS_CASES, NEG_CASES, RUNS = 116, 35, 3
llm = {"ChatGPT, plain prompt": (311, 63), "ChatGPT, engineered prompt": (339, 26)}
transfer = {}
for name, (tp, fp) in llm.items():
    s, f = tp / (POS_CASES * RUNS), fp / (NEG_CASES * RUNS)
    # intervals use the number of distinct cases, since the three runs of one case are not independent
    s_ci = cp(round(s * POS_CASES), POS_CASES); f_ci = cp(round(f * NEG_CASES), NEG_CASES)
    row = dict(tp=tp, fp=fp, recall=s, fpr=f, recall_ci=s_ci, fpr_ci=f_ci, likelihood_ratio=s / f,
               benchmark_precision=tp / (tp + fp), benchmark_prevalence=POS_CASES / (POS_CASES + NEG_CASES), at={})
    for pi in (0.5, 0.2, 0.1, 0.05, 0.01):
        row["at"][str(pi)] = dict(precision=precision(pi, s, f), low=precision(pi, s_ci[0], f_ci[1]), high=precision(pi, s_ci[1], f_ci[0]),
                                  fpr_needed_for_half=s * pi / (1 - pi))
    transfer[name] = row
out["transfer"] = transfer

# sensitivity: leave out the 20 path sensitive negatives, which are built to be confusing (basic and miscellaneous remain: 13 + 2 cases)
easy = {"ChatGPT, plain prompt": 9, "ChatGPT, engineered prompt": 7}
out["without_path_sensitive"] = {n: dict(fpr=k / 45, precision_at_0_05=precision(0.05, transfer[n]["recall"], k / 45), precision_at_0_01=precision(0.01, transfer[n]["recall"], k / 45)) for n, k in easy.items()}
# negatives needed, all passed without a false alarm, before the false positive rate is shown (95%, one sided) to allow precision 0.5
s_eng = transfer["ChatGPT, engineered prompt"]["recall"]
out["negatives_needed"] = {str(pi): math.ceil(math.log(0.05) / math.log(1 - s_eng * pi / (1 - pi))) for pi in (0.05, 0.01, 0.001)}

# --- B. majority voting bound from the path sensitive cases ----------------------------------------------------
def min_cases_majority_wrong(wrong_runs, cases):      # three runs per case: smallest number with at least two wrong
    return max(0, math.ceil((wrong_runs - cases) / 2))
out["majority"] = dict(path_sensitive_cases=20, plain_wrong_runs=54, engineered_wrong_runs=19,
                       plain_min_cases_still_wrong=min_cases_majority_wrong(54, 20))

# --- C. how large a benchmark has to be ------------------------------------------------------------------------
static = {"SpotBugs": (20, 32), "CryptoGuard": (124, 20), "CrySL": (76, 67), "Coverity": (32, 14)}
out["static"] = {n: dict(tp=tp, fp=fp, recall=tp / 144, recall_ci=cp(tp, 144), precision=tp / (tp + fp)) for n, (tp, fp) in static.items()}
out["hoeffding_n"] = {str(eps): math.ceil(math.log(2 / 0.05) / (2 * eps**2)) for eps in (0.10, 0.05, 0.02, 0.01)}
out["hoeffding_halfwidth"] = {str(n): math.sqrt(math.log(2 / 0.05) / (2 * n)) for n in (35, 37, 116, 144, 181)}
Z = 1.959964 + 0.841621       # two sided 5% level, 80% power
out["detectable_difference"] = {str(n): Z * math.sqrt(2 * 0.9 * 0.1 / n) for n in (35, 144, 500, 2000)}
out["zero_fp_upper_35"] = 1 - 0.05 ** (1 / 35)

# --- D. ordering the repairs ------------------------------------------------------------------------------------
GRID = np.linspace(0, 80, 80001)
class Arrival:
    def __init__(self, median, shape=3.0):
        self.scale = median / math.log(2) ** (1 / shape); self.shape = shape
        F = self.F(GRID); self.cum = np.concatenate([[0], np.cumsum((F[1:] + F[:-1]) / 2 * np.diff(GRID))])
    def F(self, t): return 1 - np.exp(-(np.maximum(t, 0) / self.scale) ** self.shape)
    def H(self, t): return np.interp(t, GRID, self.cum)

# worked example: the timeline decides which of two findings goes first
ex = {}
for med in (8, 18):
    A = Arrival(med)
    ra, xa, rb, xb = 1.0, 2.0, 0.03, 20.0
    a_first = ra * (A.H(1 + xa) - A.H(xa)) + rb * (A.H(2 + xb) - A.H(xb))
    b_first = rb * (A.H(1 + xb) - A.H(xb)) + ra * (A.H(2 + xa) - A.H(xa))
    ex[str(med)] = dict(A_first=float(a_first), B_first=float(b_first), better="A" if a_first < b_first else "B")
out["flip_example"] = ex

N, INSTANCES = 10, 1000
rng = np.random.default_rng(7)
def evaluate(order, r, x, e, A):
    t = 0.0; J = 0.0
    for i in order:
        t += e[i]; J += r[i] * (A.H(t + x[i]) - A.H(x[i]))
    return float(J)

def optimum(r, x, e, A):
    """dynamic programme over subsets: the last task of a set S finishes at the total effort of S"""
    size = 1 << N
    total = np.zeros(size)
    for i in range(N):
        total[1 << i: 2 << i] = total[: 1 << i] + e[i]
    V = np.full(size, np.inf); V[0] = 0.0
    idx = np.arange(size)
    cost = [r[i] * (A.H(total + x[i]) - A.H(x[i])) for i in range(N)]
    for S in range(1, size):
        members = [i for i in range(N) if S >> i & 1]
        V[S] = min(V[S ^ (1 << i)] + cost[i][S] for i in members)
    return float(V[-1])

def greedy(r, x, e, A):
    left = list(range(N)); t = 0.0; order = []
    while left:
        i = max(left, key=lambda j: r[j] * A.F(t + x[j] + e[j]) / e[j])
        order.append(i); left.remove(i); t += e[i]
    return order

def improve(order, r, x, e, A):
    """swap neighbours while that lowers the expected loss"""
    order = list(order); best = evaluate(order, r, x, e, A); changed = True
    while changed:
        changed = False
        for k in range(len(order) - 1):
            trial = order[:]; trial[k], trial[k + 1] = trial[k + 1], trial[k]
            v = evaluate(trial, r, x, e, A)
            if v < best - 1e-12: order, best, changed = trial, v, True
    return order

names = ["random order", "severity first", "longest lifetime first", "severity per effort", "index without alarm probability",
         "index with alarm probability", "index plus neighbour swaps"]
sim = {}
for med in (8, 12, 18):
    A = Arrival(med); excess = {n: [] for n in names}
    rng = np.random.default_rng(100 + med)
    for _ in range(INSTANCES):
        w = rng.lognormal(0, 1, N)              # loss rate if exposed
        q = rng.uniform(0.05, 0.95, N)          # probability the alarm is real
        x = rng.uniform(0, 25, N)               # years the data must stay secret
        e = rng.uniform(0.2, 1.5, N)            # years of work
        r = w * q
        g = greedy(r, x, e, A)
        orders = {"random order": rng.permutation(N), "severity first": np.argsort(-w), "longest lifetime first": np.argsort(-x),
                  "severity per effort": np.argsort(-w / e), "index without alarm probability": greedy(w, x, e, A),
                  "index with alarm probability": g, "index plus neighbour swaps": improve(g, r, x, e, A)}
        best = optimum(r, x, e, A)
        for n, o in orders.items():
            excess[n].append(100 * (evaluate(list(o), r, x, e, A) / best - 1))
    sim[str(med)] = {n: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)), optimal_share=float(np.mean(np.array(v) < 1e-6))) for n, v in excess.items()}
    print("median", med, "done", flush=True)
out["simulation"] = sim
json.dump(out, open(os.path.join(DATA, "results.json"), "w"), indent=2)

# --- figures ----------------------------------------------------------------------------------------------------
def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name + ".pdf")); plt.savefig(os.path.join(FIG, name + ".png"), dpi=220); plt.close()

pis = np.logspace(-3, math.log10(0.9), 300)
plt.figure(figsize=(3.5, 2.6))
for (name, row), style, colour in zip(transfer.items(), ("--", "-"), ("#888888", "#222222")):
    plt.plot(pis, precision(pis, row["recall"], row["fpr"]), style, color=colour, label=name)
    plt.fill_between(pis, precision(pis, row["recall_ci"][0], row["fpr_ci"][1]), precision(pis, row["recall_ci"][1], row["fpr_ci"][0]), color=colour, alpha=0.15, lw=0)
plt.axvline(POS_CASES / (POS_CASES + NEG_CASES), color="red", lw=0.8, ls=":")
plt.text(0.58, 0.04, "benchmark", color="red", rotation=90, fontsize=6)
plt.xscale("log"); plt.xlabel("share of locations that really contain a misuse", fontsize=7); plt.ylabel("precision of an alarm", fontsize=7)
plt.xticks([0.001, 0.01, 0.1, 0.5], ["0.1%", "1%", "10%", "50%"], fontsize=7); plt.yticks(fontsize=7); plt.legend(fontsize=6, frameon=False)
save("fig_precision")

plt.figure(figsize=(3.5, 2.6))
b = np.linspace(0, 1, 300); a = 0.95
for ratio, style in ((5, "-"), (20, "--"), (100, ":")):
    thr = (1 - b) / ((1 - b) + (ratio - 1) * (1 - a))
    plt.plot(b, thr, style, color="#222222", label=f"a miss costs {ratio} reviews")
plt.xlabel("share of false alarms the second stage lets through (b)", fontsize=7)
plt.ylabel("filter pays off below this precision", fontsize=7); plt.xticks(fontsize=7); plt.yticks(fontsize=7); plt.legend(fontsize=6, frameon=False)
save("fig_threshold")

plt.figure(figsize=(3.8, 3.0))
labels = [n for n in names if n != "random order"]
y = np.arange(len(labels))
for k, (med, colour) in enumerate(zip(("8", "12", "18"), ("#222222", "#777777", "#bbbbbb"))):
    plt.barh(y + (k - 1) * 0.27, [sim[med][n]["mean"] for n in labels], 0.27, color=colour, label=f"median arrival {med} years")
plt.yticks(y, labels, fontsize=6); plt.gca().invert_yaxis(); plt.xscale("log")
plt.xlabel("mean loss above optimum (%)", fontsize=7); plt.xticks(fontsize=7); plt.legend(fontsize=6, frameon=False)
save("fig_order")

print(json.dumps({k: out[k] for k in ("transfer", "majority", "static", "hoeffding_n", "hoeffding_halfwidth", "detectable_difference", "zero_fp_upper_35", "flip_example", "simulation")}, indent=1))
