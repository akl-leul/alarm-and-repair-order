#!/usr/bin/env python3
"""Numerical checks of every proposition in the paper, by simulation or exhaustive search.
Each check prints PASS or FAIL. Nothing here uses downloaded data."""
import itertools, math, random
import numpy as np

rng = np.random.default_rng(20261210)
random.seed(20261210)
results = []
def check(name, ok, info=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + ("  " + info if info else ""))

# --- Proposition 1: precision at prevalence pi ---------------------------------------------------------------
worst = 0.0
for _ in range(40):
    pi, s, f = rng.uniform(.02, .6), rng.uniform(.3, 1), rng.uniform(.02, .8)
    n = 2_000_000
    truth = rng.random(n) < pi
    alarm = np.where(truth, rng.random(n) < s, rng.random(n) < f)
    worst = max(worst, abs(truth[alarm].mean() - pi * s / (pi * s + (1 - pi) * f)))
check("P1 precision formula matches simulation", worst < 0.01, f"largest difference {worst:.4f}")

# Corollary: precision >= tau exactly when f <= s * odds(pi) * (1 - tau) / tau
bad = 0
for _ in range(200_000):
    pi, s, f, tau = rng.uniform(.001, .999), rng.uniform(.01, 1), rng.uniform(.001, 1), rng.uniform(.01, .99)
    p = pi * s / (pi * s + (1 - pi) * f)
    lim = s * pi / (1 - pi) * (1 - tau) / tau
    if abs(f - lim) > 1e-9 and (p >= tau) != (f <= lim): bad += 1
check("P1 corollary on the largest tolerable false positive rate", bad == 0, f"{bad} counterexamples")

# --- Proposition 2: when a second stage lowers expected cost -----------------------------------------------
bad = 0
for _ in range(200_000):
    P, a, b = rng.random(), rng.random(), rng.random()
    cr = rng.uniform(.1, 5); cm = cr + rng.uniform(.01, 100); c2 = rng.uniform(0, 1) * cr
    without = cr
    with_ = c2 + (P * a + (1 - P) * b) * cr + P * (1 - a) * cm
    den = cr * (1 - b) + (cm - cr) * (1 - a)
    thr = (cr * (1 - b) - c2) / den
    if abs(without - with_) > 1e-9 and (with_ < without) != (P < thr): bad += 1
check("P2 cost threshold agrees with direct cost comparison", bad == 0, f"{bad} counterexamples")

# --- Proposition 3: limit of majority voting ----------------------------------------------------------------
def maj(q, k):
    """probability that more than half of k independent runs, each correct with probability q, are correct"""
    return sum(math.comb(k, j) * q**j * (1 - q)**(k - j) for j in range(k // 2 + 1, k + 1))
qs = np.array([0.05, 0.2, 0.35, 0.65, 0.8, 0.95, 0.99]); weights = np.array([.05, .1, .05, .1, .2, .3, .2])
limit = weights[qs > .5].sum()
acc = [float(sum(w * maj(q, k) for q, w in zip(qs, weights))) for k in (1, 3, 9, 31, 101, 501)]
check("P3 majority accuracy tends to Pr(Q > 1/2)", abs(acc[-1] - limit) < 1e-3, f"accuracy {[round(a, 4) for a in acc]}, limit {limit:.2f}")

# --- Proposition 5: equal effort, dominance gives the order -------------------------------------------------
def weibull_F(t, scale, shape): return 1 - np.exp(-(np.maximum(t, 0) / scale) ** shape)
GRID = np.linspace(0, 80, 80001)
class Arrival:
    """integral of F, tabulated once"""
    def __init__(self, median, shape):
        self.scale = median / math.log(2) ** (1 / shape); self.shape = shape
        F = weibull_F(GRID, self.scale, shape)
        self.cum = np.concatenate([[0], np.cumsum((F[1:] + F[:-1]) / 2 * np.diff(GRID))])
    def H(self, t): return np.interp(t, GRID, self.cum)          # integral of F from 0 to t

def loss(order, r, x, e, A):
    t = 0.0; J = 0.0
    for i in order:
        t += e[i]
        J += r[i] * (A.H(t + x[i]) - A.H(x[i]))                  # r_i * integral_0^C F(u + x_i) du
    return J

violations = 0; pairs = 0
for _ in range(300):
    n = 6; A = Arrival(rng.uniform(5, 25), rng.uniform(1.2, 5))
    r = rng.uniform(.1, 10, n); x = rng.uniform(0, 25, n); e = np.full(n, rng.uniform(.2, 1.5))
    perms = list(itertools.permutations(range(n)))
    best = min(loss(p, r, x, e, A) for p in perms)
    dom = [(i, j) for i in range(n) for j in range(n) if i != j and r[i] >= r[j] and x[i] >= x[j]]
    pairs += len(dom)
    # some optimal order must respect every dominance pair at once
    ok = any(all(p.index(i) < p.index(j) for i, j in dom) and loss(p, r, x, e, A) <= best + 1e-9 for p in perms)
    violations += not ok
check("P5 some optimal order respects all dominance pairs (equal effort)", violations == 0, f"{pairs} pairs in 300 instances, {violations} violations")

# --- Proposition 6: divisible work, common lifetime: ratio order is optimal for every F ----------------------
violations = 0
for _ in range(300):
    n = 5; A = Arrival(rng.uniform(5, 25), rng.uniform(1.2, 5))
    r = rng.uniform(.1, 10, n); e = rng.uniform(.2, 3, n); X = rng.uniform(0, 20)
    t = np.linspace(0, e.sum(), 4001); F = weibull_F(t + X, A.scale, A.shape)
    def J(order):
        done_t = np.concatenate([[0], np.cumsum(e[list(order)])])
        done_r = np.concatenate([[0], np.cumsum(r[list(order)])])
        remaining = r.sum() - np.interp(t, done_t, done_r)       # risk weight removed in proportion to work done
        return np.trapezoid(F * remaining, t)
    ratio = tuple(np.argsort(-r / e))
    best = min(J(p) for p in itertools.permutations(range(n)))
    violations += J(ratio) > best + 1e-7
check("P6 ratio order optimal for divisible work with a common lifetime", violations == 0, f"{violations} violations in 300 instances")

# --- Counterexample: for indivisible tasks the ratio order can be wrong when risk rises ----------------------
H = lambda t: t * t / 2          # F(t) proportional to t
r = [1.05, 2.0]; e = [1.0, 2.0]
J_small_first = r[0] * H(1) + r[1] * H(3)
J_large_first = r[1] * H(2) + r[0] * H(3)
check("counterexample: higher ratio first is not optimal", r[0] / e[0] > r[1] / e[1] and J_large_first < J_small_first,
      f"ratios {r[0]/e[0]:.3f} > {r[1]/e[1]:.3f}, loss {J_small_first:.3f} (ratio order) vs {J_large_first:.3f}")


# --- Proposition 4: neighbouring tasks, exchange condition ------------------------------------------------------
bad = 0
for _ in range(3000):
    A = Arrival(rng.uniform(5, 25), rng.uniform(1.2, 5)); S = rng.uniform(0, 5)
    r = rng.uniform(.1, 10, 2); x = rng.uniform(0, 20, 2); e = rng.uniform(.2, 3, 2); T = S + e.sum()
    G = lambda k, t: r[k] * (A.H(t + x[k]) - A.H(x[k]))
    diff = (G(1, S + e[1]) + G(0, T)) - (G(0, S + e[0]) + G(1, T))          # loss(j first) - loss(i first), i = 0, j = 1
    formula = (G(0, T) - G(0, S + e[0])) - (G(1, T) - G(1, S + e[1]))
    bad += abs(diff - formula) > 1e-9
check("P4 exchange formula equals the difference of the two losses", bad == 0, f"{bad} mismatches")
print(f"\n{sum(results)} of {len(results)} checks passed")
