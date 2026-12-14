'''Minutes per diary with each kind of company, at work and at home 9am-5pm, and free.'''
import numpy as np
import pandas as pd

from lib import PRO, atus, diaries

WHO = {'partner': [20, 21], 'household': range(20, 31), 'relative': [51, 52, 53], 'friend': [54],
       'acquaintance': [56], 'social': [40, *range(51, 59)], 'coworker': [59, 60, 61, 62]}
DAY = 300, 780   # 9am-5pm
K = ['TUCASEID', 'TUACTIVITY_N']


def company(a, w):
    for c, codes in WHO.items():
        a = a.merge(w[w.TUWHO_CODE.isin(codes)][K].drop_duplicates().assign(**{c: 1}), on=K, how='left')
    a = a.fillna(dict.fromkeys(WHO, 0))
    dur, code, home = a.TUACTDUR24, a.TRCODEP, a.TEWHERE == 1
    day = (np.minimum(a.TUCUMDUR24, DAY[1]) - np.maximum(a.TUCUMDUR24 - dur, DAY[0])).clip(lower=0)
    sleep = code.between(10100, 10199)
    busy = sleep | code.between(50100, 50199) | code.between(180500, 180599)   # sleep, work, commute
    t = pd.DataFrame({c: dur * a[c] for c in WHO})
    t['partner_home'] = dur * a.partner * home
    t['work_day'] = day * (a.TEWHERE == 2)
    t['home_day'] = day * (home & ~sleep)
    t['free'] = dur * ~busy
    return t.groupby(a.TUCASEID).sum()


def members(a, w):
    h = w[w.TULINENO > 1][K + ['TULINENO']].drop_duplicates().merge(a[K + ['TUACTDUR24']], on=K)
    h = h.groupby(['TUCASEID', 'TULINENO']).TUACTDUR24.sum().reset_index()
    return h.set_axis(['caseid', 'line', 'minutes'], axis=1)


def main():
    ids = set(diaries().caseid)
    a = atus('act', usecols=K + ['TUACTDUR24', 'TUCUMDUR24', 'TEWHERE', 'TRCODEP']).query('TUCASEID in @ids')
    w = atus('who', usecols=K + ['TULINENO', 'TUWHO_CODE']).query('TUCASEID in @ids')
    company(a, w).reindex(sorted(ids), fill_value=0).rename_axis('caseid').to_csv(PRO / 'who_min.csv')
    members(a, w).to_csv(PRO / 'hh_min.csv', index=False)


if __name__ == '__main__':
    main()
