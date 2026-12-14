'''Time with friends measured 16 ways, each against the rise in remote work across 22 job groups.'''
import numpy as np
import pandas as pd

from est import cells, dose, pct
from lib import atus, diaries, read, save

K = ['TUCASEID', 'TUACTIVITY_N']
EVE, LATE, AFT = 780, 1080, 660   # 5pm, 10pm, 3pm, in minutes from 4am
DAYS = ['study', 'soc_overlap', 'soc_cross5', 'soc_cross10', 'soc_any',
        'all_inside', 'all_overlap', 'all_cross5', 'all_cross10', 'all_any']
AMOUNT = ['min_soc_eve', 'min_soc', 'min_other', 'friend', 'min_3to5', 'episodes']


def episodes(ids):
    '''Activities with a friend present, with start, end and whether socializing.'''
    a = atus('act', usecols=K + ['TUACTDUR24', 'TUCUMDUR24', 'TRCODEP']).query('TUCASEID in @ids')
    w = atus('who', usecols=K + ['TUWHO_CODE']).query('TUCASEID in @ids and TUWHO_CODE == 54')
    a = a.merge(w[K].drop_duplicates(), on=K)
    return a.assign(e=a.TUCUMDUR24, s=a.TUCUMDUR24 - a.TUACTDUR24, soc=a.TRCODEP.between(120100, 120299))


def measures(a):
    inside, overlap = (a.s >= EVE) & (a.e <= LATE), (a.e > EVE) & (a.s < LATE)
    cross5, cross10 = (a.s < EVE) & (a.e > EVE), (a.s < LATE) & (a.e > LATE)
    eve = (np.minimum(a.e, LATE) - np.maximum(a.s, EVE)).clip(lower=0)
    aft = (np.minimum(a.e, EVE) - np.maximum(a.s, AFT)).clip(lower=0)
    m = pd.DataFrame({'soc_overlap': a.soc & overlap, 'soc_cross5': a.soc & cross5, 'soc_cross10': a.soc & cross10,
                      'soc_any': a.soc, 'all_inside': inside, 'all_overlap': overlap, 'all_cross5': cross5,
                      'all_cross10': cross10, 'all_any': True})
    m = 100 * m.groupby(a.TUCASEID).any()
    n = pd.DataFrame({'min_soc_eve': eve * a.soc, 'min_soc': a.TUACTDUR24 * a.soc,
                      'min_other': a.TUACTDUR24 * ~a.soc, 'min_3to5': aft, 'episodes': 1})
    return m.join(n.groupby(a.TUCASEID).sum())


def main():
    w = diaries().merge(read('who_min.csv'), on='caseid').query('og > 0')
    w = w.rename(columns={'share_any_socializing_with_friends_5to10': 'study'})
    m = measures(episodes(set(w.caseid))).rename_axis('caseid').reset_index()
    w = w.merge(m, on='caseid', how='left').fillna(dict.fromkeys(m.columns[1:], 0))
    rise = read('rise.csv').set_index('og').rise
    rows = []
    for y in DAYS + AMOUNT:
        b, se = dose(cells(w, y), rise)
        pl, _ = dose(cells(w[w.post == 0], y, 'late'), rise)
        pre = w[w.post == 0]
        rows.append(dict(outcome=y, kind='days' if y in DAYS else 'amount',
                         base=np.average(pre[y], weights=pre.weights), pct=pct(b),
                         lo=pct(b - 2.08 * se), hi=pct(b + 2.08 * se), placebo=pct(pl)))   # t, 21 df
    save(pd.DataFrame(rows).round(3), 'friend.csv', index=False)


if __name__ == '__main__':
    main()
