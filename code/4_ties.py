'''Share of ties held with remote-capable workers, by kind of tie, from the ten-job question of the 2018 GSS,
corrected on partners.'''
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from lib import gss, read, sample, save, xwalk

# item: remote-capable, occupation codes
JOBS = {'knwexec': (1, [10, 20]), 'knwhrman': (1, [130, 136]), 'knwlawyr': (1, [2100, 2105, 2110]),
        'knwtcher': (1, [2300, 2310, 2320, 2330]), 'knwnurse': (0, [3130, 3255, 3256, 3258, 3500]),
        'knwcop': (0, [3820, 3850, 3870]), 'knwclenr': (0, [4220, 4230]), 'knwcuttr': (0, [4500, 4510]),
        'knwmchnc': (0, [7150, 7200, 7210]), 'knwbus': (0, [9120, 9121, 9122, 9130])}
RC = np.array([v[0] for v in JOBS.values()])
B = 999


def rate(named, asked):
    '''log ratio of tie rates into remote-capable jobs, remote-capable vs on-site (cloglog)'''
    J = len(RC)
    g, j = np.repeat([0, 1], J), np.tile(np.arange(J), 2)
    X = np.column_stack([np.eye(J)[j], g, g * RC[j]])
    y, n = named.ravel(), asked.ravel()
    b = np.zeros(J + 2)
    b[:J] = np.log(-np.log(1 - y.sum() / n.sum()))
    for _ in range(100):
        eta = X @ b
        mu, dmu = 1 - np.exp(-np.exp(eta)), np.exp(eta - np.exp(eta))
        W = n * dmu ** 2 / (mu * (1 - mu))
        new = np.linalg.solve((X * W[:, None]).T @ X, X.T @ (W * (eta + (y / n - mu) / dmu)))
        if np.abs(new - b).max() < 1e-10:
            break
        b = new
    return new[-1]


def shares(c, p):
    '''on-site and remote-capable shares, ties balanced across groups'''
    def share(t):
        return 1 / (1 + np.exp(-(t + np.array([0, c]))))
    t = brentq(lambda t: share(t) @ [1 - p, p] - p, -30, 30)
    return share(t)


def sums(rc, named, asked, w):
    g = np.column_stack([rc == 0, rc == 1]) * w[:, None]
    return g.T @ (named * asked), g.T @ asked


def kappa(pairs, w):
    '''correction: partner sorting from all jobs over sorting from the ten jobs'''
    rc, x = pairs.rc.values, pairs.x.values
    on, rem = np.average(x[rc == 0], weights=w[rc == 0]), np.average(x[rc == 1], weights=w[rc == 1])
    truth = np.log(rem / (1 - rem)) - np.log(on / (1 - on))
    held = np.column_stack([pairs.job.isin(v[1]) for v in JOBS.values()]) * 1.
    return truth / rate(*sums(rc, held, np.ones_like(held), w))


def answers():
    x = xwalk().query("period == '2011_2019'").rename(columns={'PEIO1OCD': 'occ10'})
    g = gss(['wrkstat', 'occ10', 'wtssps', *JOBS])
    g = g[g.knwlawyr.notna() & g.wrkstat.isin([1, 2])].merge(x, on='occ10').dropna(subset=['wfh'])
    a = g[list(JOBS)].values
    ok = ~np.isnan(a)
    # closest person known: 1 relative, 2 close friend, 3 someone else
    kinds = {'relative': (a == 1, ok), 'friend': (a == 2, ok & (a != 1)), 'friend, as recorded': (a == 2, ok),
             'acquaintance': (a == 3, ok & (a != 1) & (a != 2))}
    return (g.wfh.values >= .75) * 1, g.wtssps.values, kinds


def main():
    s = sample()
    p = np.average(s.rc[s.post == 0], weights=s.weights[s.post == 0])
    rc, w, kinds = answers()
    pairs = read('hh_jobs.csv').query("tie == 'partner'").merge(s[s.post == 0], on='caseid')
    occ, pos = np.unique(pairs.occ, return_inverse=True)
    rng = np.random.default_rng(1)

    k = kappa(pairs, pairs.weights.values)
    kb = [kappa(pairs, pairs.weights.values * rng.multinomial(len(occ), np.full(len(occ), 1 / len(occ)))[pos])
          for _ in range(B)]
    resample = rng.multinomial(len(w), np.full(len(w), 1 / len(w)), size=B)

    rows = []
    for kind, (named, asked) in kinds.items():
        est = shares(k * rate(*sums(rc, named, asked, w)), p)
        boot = np.array([shares(kk * rate(*sums(rc, named, asked, w * m)), p) for kk, m in zip(kb, resample)])
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        gap = np.quantile(boot[:, 1] - boot[:, 0], [.025, .975])
        rows.append(dict(kind=kind, gC=est[0], gT=est[1], gap=est[1] - est[0], gC_lo=lo[0], gC_hi=hi[0],
                         gT_lo=lo[1], gT_hi=hi[1], gap_lo=gap[0], gap_hi=gap[1], kappa=k))
    save(pd.DataFrame(rows).set_index('kind').round(4), 'ties.csv')
    lo, hi = np.quantile(kb, [.025, .975])
    kap = pd.Series({'kappa': k, 'kappa_lo': lo, 'kappa_hi': hi, 'pairs': len(pairs)})
    save(kap.round(3).to_frame('value'), 'kappa.csv')


if __name__ == '__main__':
    main()
