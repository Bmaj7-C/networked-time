'''Minutes with the partner at home on the rise in one's own and the partner's job group; event study by year.'''
import numpy as np
import pandas as pd

from est import glm, vcov
from lib import diaries, read, save

def design(c, z, ends=('own', 'partner')):
    rise = {'own': c.t * z[c.og], 'partner': c.t * z[c.pg]}
    return np.column_stack([*(rise[e] for e in ends), c.t * (c.og == 0), c.t * (c.pg == 0), c.t,
                            pd.get_dummies(c.og), pd.get_dummies(c.pg)]).astype(float)


def cells(x, t):
    x = x.assign(t=t, wy=x.weights * x.partner_home)
    return x.groupby(['og', 'pg', 't']).agg(w=('weights', 'sum'), wy=('wy', 'sum')).reset_index()


def fit(c, z, ends=('own', 'partner')):
    w = (c.w / c.w.mean()).values
    b, bread, scores = glm(design(c, z, ends), (c.wy / c.w).values, w, log=False)
    return b, vcov(bread, scores, c.og.values, c.pg.values)


def pooled(x, z):
    c = cells(x, x.post)
    b, V = fit(c, z)
    own_only, V1 = fit(c, z, ['own'])
    w = (c.w / c.w.mean()).values
    sorting = glm(design(c, z, ['own']), (c.t * z[c.pg]).values, w, log=False)[0][0]   # partner's rise on own
    pre = x[x.post == 0]
    base = np.average(pre.partner_home, weights=pre.weights)
    d_se = np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    return pd.Series({
        'own': b[0], 'own_se': np.sqrt(V[0, 0]), 'partner': b[1], 'partner_se': np.sqrt(V[1, 1]),
        'difference': b[0] - b[1], 'difference_se': d_se,
        'comparison': own_only[0], 'comparison_se': np.sqrt(V1[0, 0]), 'sorting': sorting,
        'overall': b[0] + b[1], 'missed_share': (1 - sorting) * b[1] / (b[0] + b[1]),
        'own_pct': 100 * b[0] / base, 'partner_pct': 100 * b[1] / base,
        'partner_pct_lo': 100 * (b[1] - 1.96 * np.sqrt(V[1, 1])) / base,
        'partner_pct_hi': 100 * (b[1] + 1.96 * np.sqrt(V[1, 1])) / base, 'base': base, 'diaries': len(x),
        'difference_lo': b[0] - b[1] - 1.96 * d_se, 'difference_hi': b[0] - b[1] + 1.96 * d_se})


def by_year(x, z):
    """event study: own and partner's rise interacted with each year, relative to the 2011-2019 average"""
    c = x.assign(wy=x.weights * x.partner_home).groupby(['og', 'pg', 'year'])
    c = c.agg(w=('weights', 'sum'), wy=('wy', 'sum')).reset_index()
    years = sorted(c.year.unique())
    est = [y for y in years if y != 2019]                 # 2019 omitted, then re-centered
    yr = pd.get_dummies(c.year).astype(float)
    X = np.column_stack([*((c.year == y) * z[c.og] for y in est), *((c.year == y) * z[c.pg] for y in est),
                         yr.values * (c.og == 0).values[:, None], yr.values * (c.pg == 0).values[:, None],
                         yr, pd.get_dummies(c.og), pd.get_dummies(c.pg)]).astype(float)
    b, bread, scores = glm(X, (c.wy / c.w).values, (c.w / c.w.mean()).values, log=False)
    n = len(est)
    V = vcov(bread, scores, c.og.values, c.pg.values)[:2 * n, :2 * n]
    # map estimates to all years (2019 = 0), then subtract the 2011-2019 mean
    A = np.zeros((len(years), n))
    for i, y in enumerate(est):
        A[years.index(y), i] = 1
    pre = np.array([y < 2020 for y in years]) / sum(y < 2020 for y in years)
    L = A - np.outer(np.ones(len(years)), pre @ A)
    out = {'year': years}
    for k, end in enumerate(('own', 'partner')):
        part = slice(k * n, (k + 1) * n)
        out[end] = L @ b[part]
        out[f'{end}_se'] = np.sqrt(np.diag(L @ V[part, part] @ L.T))
    return pd.DataFrame(out).set_index('year')


def main():
    x = diaries().merge(read('who_min.csv'), on='caseid').query('has_p')
    z = np.r_[0, read('rise.csv').set_index('og').rise.reindex(range(1, 23))] / 10
    save(pooled(x, z).round(3).to_frame('value'), 'partner.csv')
    save(by_year(x, z).round(3), 'partner_year.csv')


if __name__ == '__main__':
    main()
