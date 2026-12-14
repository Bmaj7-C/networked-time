'''Effect of the rise in remote work across 22 job groups: Poisson, permutation test, placebo.'''
import numpy as np
import pandas as pd

from est import cells, dose, pct
from lib import diaries, read, save, wmeans

Y = ['coworker', 'alone', 'household', 'partner', 'relative', 'friend', 'acquaintance', 'social',
     'work_day', 'home_day', 'free', 'partner_home']
FIG = ['coworker', 'alone', 'partner', 'friend']
PRE = range(2011, 2020)
B = 999


def effect(w, y, rise, rng):
    c = cells(w, y)
    b, se = dose(c, rise)
    perm = [np.divide(*dose(c, pd.Series(rng.permutation(rise.values), rise.index))) for _ in range(B)]
    placebo, placebo_se = dose(cells(w[w.post == 0], y, 'late'), rise)
    minutes, minutes_se = dose(c, rise, log=False)
    pre = w[w.post == 0]
    return dict(outcome=y, base=np.average(pre[y], weights=pre.weights),
                pct=pct(b), lo=pct(b - 2.08 * se), hi=pct(b + 2.08 * se),   # t, 21 df
                p_perm=(1 + (np.abs(perm) >= abs(b / se)).sum()) / (B + 1),
                placebo=pct(placebo), placebo_lo=pct(placebo - 2.08 * placebo_se),
                placebo_hi=pct(placebo + 2.08 * placebo_se), minutes=minutes, minutes_se=minutes_se,
                n=len(w), n_pre=int((w.post == 0).sum()),
                se=100 * np.exp(b) * se, placebo_se=100 * np.exp(placebo) * placebo_se)   # in percent


def by_group(w, rise):
    m = wmeans(w, FIG, ['og', 'post']).unstack()
    g = pd.DataFrame({y: 100 * (m[y][1] / m[y][0] - 1) for y in FIG})
    return g.join(rise).join(w.groupby('og').size().rename('diaries'))


def by_year(w, rise):
    rows = []
    for year in sorted(w.year.unique()):
        s = w[w.year.isin(PRE) | (w.year == year)].assign(t=lambda x: (x.year == year) * 1)   # against 2011-2019
        for y in ['coworker', 'alone', 'friend']:
            b, se = dose(cells(s, y, 't'), rise)
            rows.append([year, y, pct(b), pct(b - 1.96 * se), pct(b + 1.96 * se)])
    return pd.DataFrame(rows, columns=['year', 'outcome', 'pct', 'lo', 'hi'])


def main():
    w = diaries().merge(read('who_min.csv'), on='caseid').query('og > 0')
    rise = read('rise.csv').set_index('og').rise
    rng = np.random.default_rng(1)
    save(pd.DataFrame([effect(w, y, rise, rng) for y in Y]).set_index('outcome').round(3), 'did.csv')
    save(by_group(w, rise).round(3), 'did_groups.csv')
    save(by_year(w, rise).round(3), 'did_year.csv', index=False)


if __name__ == '__main__':
    main()
