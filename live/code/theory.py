"""Closed-form quantities and a simulator for the Gaussian noisy-selection model.

Model (one generation): K candidates with true improvements Delta_k ~ N(mu, s^2); measured
paired improvements dhat_k = Delta_k + eps_k, eps_k ~ N(0, e^2), e^2 = v / n.
The loop picks k* = argmax dhat_k and commits it iff dhat_k* > tau.
"""
import numpy as np
from scipy import integrate, stats

_Z = np.linspace(-8, 8, 4001)


def max_density(K):
    """Density of the max of K iid standard normals on the grid _Z."""
    return K * stats.norm.pdf(_Z) * stats.norm.cdf(_Z) ** (K - 1)


def kappa(K):
    return float(np.trapezoid(_Z * max_density(K), _Z))


def one_step(mu, s, e, K, tau=0.0):
    """Expected (true gain, measured gain, accept prob) of one generation.

    With M = mu + sig*Z_(K) the best measured improvement and h2 = s^2/sig^2,
    E[Delta_k* | M] = mu + h2 (M - mu), so
      true gain     = E[(mu + h2 (M - mu)) 1{M > tau}]
      measured gain = E[M 1{M > tau}].
    """
    sig = np.sqrt(s * s + e * e)
    h2 = s * s / (sig * sig)
    M = mu + sig * _Z
    w = max_density(K) * (M > tau)
    true = np.trapezoid((mu + h2 * (M - mu)) * w, _Z)
    meas = np.trapezoid(M * w, _Z)
    pacc = np.trapezoid(w, _Z)
    return float(true), float(meas), float(pacc)


def bayes_tau(mu, s, e):
    """Threshold at which the posterior mean of the best-measured candidate is zero."""
    return -mu * (e * e) / max(s * s, 1e-12)


def simulate(K, n, T, v=0.2, f0=0.1, fstar=0.8, a=0.25, beta=1.0, b=1.0, rule="greedy",
             fresh=False, reps=2000, seed=0, B=None):
    """Monte-Carlo trajectories of (gold, proxy) under a shrinking proposal distribution.

    Proposal quality depends on the gap g = fstar - f:  s(g) = a * g**beta, mu(g) = -b * s(g).
    rule: 'greedy' (tau=0), 'always', 'oracle_bayes' (true mu, s), 'eb' (Bayes with estimated
    mu, s from a running window of measured candidates), 'mcnemar' approximated as a z-test.
    If B is given, n is ignored and (K, n) are chosen each generation to keep K*n = B
    (used with rule='eb_adapt').
    """
    rng = np.random.default_rng(seed)
    f = np.full(reps, f0)
    proxy = np.full(reps, f0) + rng.normal(0, np.sqrt(v / n), reps) * (0 if fresh else 1)
    gold_traj, proxy_traj = [f.copy()], [proxy.copy()]
    hist_d = [[] for _ in range(reps)]
    evals = np.zeros(reps)
    for t in range(T):
        g = np.clip(fstar - f, 1e-6, None)
        s = a * g ** beta
        mu = -b * s
        e = np.sqrt(v / n)
        delta = mu[:, None] + s[:, None] * rng.standard_normal((reps, K))
        dhat = delta + e * rng.standard_normal((reps, K))
        k = dhat.argmax(1)
        best = dhat[np.arange(reps), k]
        tru = delta[np.arange(reps), k]
        if rule == "greedy":
            acc = best > 0
        elif rule == "always":
            acc = np.ones(reps, bool)
        elif rule == "oracle_bayes":
            acc = best > -mu * e * e / (s * s)
        elif rule == "mcnemar":
            acc = best > 1.645 * e
        elif rule == "eb":
            acc = np.zeros(reps, bool)
            for r in range(reps):
                hist_d[r].extend(dhat[r].tolist())
                h = np.array(hist_d[r][-32:])
                if len(h) < 6:
                    acc[r] = best[r] > 1.645 * e
                    continue
                m_hat = h.mean()
                s2_hat = max(h.var(ddof=1) - e * e, 1e-8)
                post = m_hat + s2_hat / (s2_hat + e * e) * (best[r] - m_hat)
                acc[r] = post > 0
        else:
            raise ValueError(rule)
        evals += K * n
        f = np.where(acc, f + tru, f)
        if fresh:
            proxy = f + rng.normal(0, np.sqrt(v / n), reps)
        else:
            proxy = np.where(acc, proxy + best, proxy)
        gold_traj.append(f.copy())
        proxy_traj.append(proxy.copy())
    return np.array(gold_traj), np.array(proxy_traj)


def simulate_items(K, n, T, q=0.2, f0=0.1, fstar=0.8, a=0.25, beta=1.0, b=1.0, rule="greedy",
                   fresh=False, leak=0.0, reps=500, seed=0):
    """Item-level model of a reused (or fresh) selection set.

    A candidate derived from the incumbent flips each item independently: wrong->right w.p. p_up,
    right->wrong w.p. p_dn, targeting a Gaussian proposed effect with discordance q. At the
    accuracy boundaries the flip probabilities are clipped, so the realized population effect
    is recomputed from those probabilities rather than the unachievable proposed effect.
    On the selection set the incumbent's actual 0/1 vector is tracked, so a lucky
    incumbent (D-accuracy above f) has fewer items to gain and more to lose: reuse regresses to the mean.
    `leak` > 0 multiplies p_up on the selection set only (proposals tailored to D's failures).
    The `oracle_bayes` option uses the Gaussian threshold as an approximation after clipping.
    Returns (gold, proxy) trajectories of shape (T+1, reps).
    """
    if not 0.0 <= f0 <= 1.0:
        raise ValueError("f0 must be a probability in [0, 1]")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be a probability in [0, 1]")
    rng = np.random.default_rng(seed)
    f = np.full(reps, f0)
    D = (rng.random((reps, n)) < f0).astype(np.int8)
    gold, proxy = [f.copy()], [D.mean(1)]
    for t in range(T):
        if fresh:
            D = (rng.random((reps, n)) < f[:, None]).astype(np.int8)
        g = np.clip(fstar - f, 1e-6, None)
        s = a * g ** beta
        mu = -b * s
        delta = mu[:, None] + s[:, None] * rng.standard_normal((reps, K))
        delta = np.clip(delta, -q, q)
        p_up = np.clip(np.divide(q + delta, 2 * (1 - f[:, None]),
                                out=np.zeros_like(delta), where=f[:, None] < 1), 0, 1)
        p_dn = np.clip(np.divide(q - delta, 2 * f[:, None],
                                out=np.zeros_like(delta), where=f[:, None] > 0), 0, 1)
        u = rng.random((reps, K, n))
        up = (D[:, None, :] == 0) & (u < np.clip(p_up[:, :, None] * (1 + leak), 0, 1))
        dn = (D[:, None, :] == 1) & (u < p_dn[:, :, None])
        dhat = (up.sum(2) - dn.sum(2)) / n
        k = dhat.argmax(1)
        best = dhat[np.arange(reps), k]
        if rule == "greedy":
            acc = best > 0
        elif rule == "oracle_bayes":
            e2 = q / n
            acc = best > -mu * e2 / (s * s)
        else:
            raise ValueError(rule)
        selected_up = p_up[np.arange(reps), k]
        selected_dn = p_dn[np.arange(reps), k]
        candidate_f = (1 - f) * selected_up + f * (1 - selected_dn)
        f = np.where(acc, candidate_f, f)
        newD = D.copy()
        sel = np.where(acc)[0]
        newD[sel] = (D[sel] | up[sel, k[sel]]) & ~dn[sel, k[sel]]
        D = newD.astype(np.int8)
        gold.append(f.copy())
        proxy.append(D.mean(1))
    return np.array(gold), np.array(proxy)



def simulate_general(mu_fn, s_fn, v, vcc, K, n, T, f0, rule="greedy", reps=2000, seed=0, tau=0.0):
    """Gaussian random-effects loop with state-dependent proposals (for calibrated prediction).

    mu_fn(f), s_fn(f): proposal bias and spread as functions of current true accuracy f (vectorized).
    Measurement: dhat_k = Delta_k + c + eta_k, c ~ N(0, (v - vcc)/n), eta_k ~ N(0, vcc/n).
    rule: 'greedy' (commit best iff dhat > tau), 'bayes' (oracle random-effects posterior > 0).
    Returns gold trajectories (T+1, reps) and the number of commits / false commits per rep.
    """
    rng = np.random.default_rng(seed)
    f = np.full(reps, float(f0))
    traj = [f.copy()]
    commits = np.zeros(reps); false = np.zeros(reps)
    ec, eeta = np.sqrt(max(v - vcc, 0) / n), np.sqrt(vcc / n)
    for t in range(T):
        mu, s = mu_fn(f), np.maximum(s_fn(f), 1e-6)
        delta = mu[:, None] + s[:, None] * rng.standard_normal((reps, K))
        dhat = delta + ec * rng.standard_normal((reps, 1)) + eeta * rng.standard_normal((reps, K))
        k = dhat.argmax(1)
        best = dhat[np.arange(reps), k]
        tru = delta[np.arange(reps), k]
        if rule == "greedy":
            acc = best > tau
        elif rule == "bayes":
            m = dhat.mean(1)
            a = s ** 2 + eeta ** 2
            hw = s ** 2 / a
            post = mu + hw * (best - m) + hw * a / (a + K * ec ** 2) * (m - mu)
            acc = post > 0
        else:
            raise ValueError(rule)
        f = np.where(acc, f + tru, f)
        commits += acc; false += acc & (tru < 0)
        traj.append(f.copy())
    return np.array(traj), commits, false

if __name__ == "__main__":
    # sanity checks
    for K in [1, 2, 4, 8, 16]:
        print("kappa", K, round(kappa(K), 4))
    mu, s = -0.02, 0.03
    for n in [16, 64, 256, 1024]:
        e = np.sqrt(0.2 / n)
        tg, mg, pa = one_step(mu, s, e, 4, 0.0)
        tb, mb, pb = one_step(mu, s, e, 4, bayes_tau(mu, s, e))
        print(f"n={n:5d} e={e:.3f} h2={s*s/(s*s+e*e):.2f} greedy: true={tg:+.4f} meas={mg:+.4f} pacc={pa:.2f} | "
              f"bayes tau={bayes_tau(mu,s,e):.3f}: true={tb:+.4f} meas={mb:+.4f} pacc={pb:.2f}")
