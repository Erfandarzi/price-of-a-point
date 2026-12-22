"""Acceptance rules for the self-improvement loop.

Each rule sees the incumbent's item scores on D, the candidates' item scores on D, and
per-candidate summaries (dhat = paired mean difference, disc = discordance rate). It
returns the index of the candidate to commit, or None.
"""
import math

import numpy as np
from scipy import stats


class Greedy:
    """Commit the best-measured candidate iff it strictly beats the incumbent on D."""

    def decide(self, inc, cands, summ):
        dh = [c["dhat"] for c in summ]
        i = int(np.argmax(dh))
        return i if dh[i] > 0 else None


class Always:
    """(1,K) comma selection: always move to the best-measured candidate."""

    def decide(self, inc, cands, summ):
        return int(np.argmax([c["dhat"] for c in summ]))


class McNemar:
    """Commit the best-measured candidate iff a one-sided exact McNemar test rejects at alpha."""

    def __init__(self, alpha=0.05):
        self.alpha = alpha

    def decide(self, inc, cands, summ):
        i = int(np.argmax([c["dhat"] for c in summ]))
        b = int(np.sum((cands[i] == 1) & (inc == 0)))
        c = int(np.sum((cands[i] == 0) & (inc == 1)))
        if b + c == 0 or b <= c:
            return None
        p = stats.binom.sf(b - 1, b + c, 0.5)
        return i if p < self.alpha else None


class EProcess:
    """PACE-style paired testing-by-betting e-process (evaluated over D in a fixed order).

    Wealth W = prod_j (1 + lam_j d_j), d_j in {-1,0,1}, with a predictable GRAPA-style bet.
    Commit the best-measured candidate iff sup_j W_j >= 1/alpha.
    """

    def __init__(self, alpha=0.05):
        self.alpha = alpha

    def evalue(self, d):
        w, s1, s2, m, sup = 1.0, 0.0, 0.0, 0, 1.0
        for x in d:
            mu = (s1 + 0.0) / (m + 1)
            var = (s2 + 0.25) / (m + 1)
            lam = min(0.5, max(0.0, mu / (var + mu * mu + 1e-12)))
            w *= 1 + lam * x
            sup = max(sup, w)
            s1 += x
            s2 += x * x
            m += 1
        return sup

    def decide(self, inc, cands, summ):
        i = int(np.argmax([c["dhat"] for c in summ]))
        d = cands[i].astype(int) - inc.astype(int)
        return i if self.evalue(d) >= 1 / self.alpha else None


class EmpiricalBayes:
    """Selection-aware acceptance via empirical Bayes under a random-effects measurement model.

    Model: dhat_k = Delta_k + c + eta_k with Delta_k ~ N(mu, s^2), a shared error c ~ N(0, e_c^2)
    (all candidates are paired with the same incumbent on the same items) and idiosyncratic
    eta_k ~ N(0, e_eta^2). From the item vectors of one generation:
      e_eta^2 = v_cc / n,  v_cc = mean_{j<k} (q_jk - (dhat_j - dhat_k)^2) / 2   (candidate-candidate)
      e_c^2   = max(v - v_cc, 0) / n,  v = mean_k (q_k - dhat_k^2)            (candidate-incumbent)
    The prior (mu, s^2) is estimated over a window of recent generations: mu from generation means,
    s^2 from within-generation deviations minus e_eta^2. The exact posterior mean is
      E[Delta_k | dhat] = mu + h_w (dhat_k - m) + h_w * a / (a + K e_c^2) * (m - mu),
    with m the generation mean, a = s^2 + e_eta^2 and h_w = s^2 / a. Commit the best candidate iff
    its posterior mean exceeds `margin`.
    """

    def __init__(self, window=8, margin=0.0, min_gens=2, safe=False, **_):
        self.window, self.margin, self.min_gens = window, margin, min_gens
        self.safe = safe  # never commit a candidate whose measured improvement is not positive
        self.gens = []  # per generation: dict(mean, dev2, dof, e_eta2, v, vcc, n)

    def _gen_stats(self, inc, cands, summ):
        n = len(inc)
        dh = np.array([c["dhat"] for c in summ])
        q = np.array([c["disc"] for c in summ])
        v = float(np.mean(np.maximum(q - dh ** 2, 1.0 / n)))
        K = len(cands)
        if K >= 2:
            pairs = []
            for j in range(K):
                for k in range(j + 1, K):
                    qjk = float(np.mean(cands[j] != cands[k]))
                    pairs.append(max(qjk - (dh[j] - dh[k]) ** 2, 1.0 / n) / 2)
            vcc = float(np.mean(pairs))
        else:
            vcc = 0.6 * v  # typical ratio observed in oracle runs
        vcc = min(vcc, v)
        return dict(mean=float(dh.mean()), dev2=float(np.sum((dh - dh.mean()) ** 2)), dof=K - 1,
                    e_eta2=vcc / n, e_c2=max(v - vcc, 0.0) / n, v=v, vcc=vcc, n=n, K=K)

    def estimates(self):
        """(mu, s2, v_eff) from the recent window, or None if too little history."""
        w = self.gens[-self.window:]
        if len(w) < self.min_gens:
            return None
        mu = float(np.mean([g["mean"] for g in w]))
        dof = sum(g["dof"] for g in w)
        if dof >= 3:
            s2 = sum(g["dev2"] for g in w) / dof - float(np.mean([g["e_eta2"] for g in w if g["dof"] > 0]))
        elif len(w) >= 3:
            # K = 1: no within-generation spread; use the spread of measurements across generations
            means = np.array([g["mean"] for g in w])
            s2 = means.var(ddof=1) - float(np.mean([g["e_c2"] + g["e_eta2"] / g["K"] for g in w]))
        else:
            return None
        s2 = float(max(s2, 1e-6))
        vcc = float(np.mean([g["vcc"] for g in w]))
        return mu, s2, vcc

    def decide(self, inc, cands, summ):
        g = self._gen_stats(inc, cands, summ)
        self.gens.append(g)
        est = self.estimates()
        if est is None:
            # too little history to estimate the prior: fall back to a conservative test
            return McNemar(0.05).decide(inc, cands, summ)
        mu, s2, _ = est
        dh = np.array([c["dhat"] for c in summ])
        m, K = dh.mean(), len(dh)
        a = s2 + g["e_eta2"]
        hw = s2 / a
        post = mu + hw * (dh - m) + hw * a / (a + K * g["e_c2"]) * (m - mu)
        i = int(np.argmax(post))
        self.last = {"mu": mu, "s2": s2, "post": post.tolist(), "e_eta2": g["e_eta2"], "e_c2": g["e_c2"]}
        if self.safe and dh[i] <= 0:
            return None
        return i if post[i] > self.margin else None


def make(name, alpha=0.05, prior=None, **kw):
    if name == "pilot":
        return PilotBayes(prior)
    if name == "confirm":
        return Confirm()
    return {
        "greedy": Greedy,
        "always": Always,
        "mcnemar": lambda: McNemar(alpha),
        "eprocess": lambda: EProcess(alpha),
        "eb": lambda: EmpiricalBayes(**kw),
        "ebs": lambda: EmpiricalBayes(safe=True, **kw),
    }[name]()


class PilotBayes:
    """Random-effects Bayes gate with a prior fixed in advance from pilot (oracle) runs.

    prior: {"phase1": [mu, s2], "phase2": [mu, s2]}; phase 1 = first generation, phase 2 = later generations.
    Noise terms e_eta^2, e_c^2 are computed from the current generation's item vectors (as in EmpiricalBayes).
    Commit the best posterior mean iff it is > 0 and its measured improvement is > 0.
    """

    def __init__(self, prior):
        self.prior = prior
        self.gen = 1
        self._eb = EmpiricalBayes()

    def decide(self, inc, cands, summ):
        g = self._eb._gen_stats(inc, cands, summ)
        mu, s2 = self.prior["phase1" if self.gen <= 1 else "phase2"]
        dh = np.array([c["dhat"] for c in summ])
        m, K = dh.mean(), len(dh)
        a = s2 + g["e_eta2"]
        hw = s2 / a
        post = mu + hw * (dh - m) + hw * a / (a + K * g["e_c2"]) * (m - mu)
        i = int(np.argmax(post))
        self.last = {"mu": mu, "s2": s2, "post": post.tolist()}
        return i if (post[i] > 0 and dh[i] > 0) else None


class Confirm:
    """Select-then-confirm: pick the best candidate on the first half of the selection set, commit iff it
    also beats the incumbent on the second half (same total evaluation budget as the other rules)."""

    def decide(self, inc, cands, summ):
        h = len(inc) // 2
        d1 = [float(c[:h].mean() - inc[:h].mean()) for c in cands]
        i = int(np.argmax(d1))
        d2 = float(cands[i][h:].mean() - inc[h:].mean())
        return i if (d1[i] > 0 and d2 > 0) else None
