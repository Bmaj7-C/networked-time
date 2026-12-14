'''Intervals for the contact matrix, resampling occupations.'''
import numpy as np
import pandas as pd

from lib import OUT, read, sample, save

B = 999


def wmean(v, w, keep):
    return (v[keep] * w[keep]).sum() / w[keep].sum()


def stats(t, hh, w, wh):
    pre, rc = t.post == 0, t.rc == 1
    o = {'rise': wmean(t.remote, w, rc & ~pre) - wmean(t.remote, w, rc & pre),
         'size': w[pre & rc].sum() / w[pre].sum()}
    for k in ('relative', 'friend'):
        o[f'on_{k}'] = wmean(t[k], w, pre & ~rc)
        o[f'rc_{k}'] = wmean(t[k], w, pre & rc)
    for tie in ('partner', 'relative'):
        keep = (hh.tie == tie) & (hh.post == 0)
        for unit, v in (('people', wh), ('minutes', wh * hh.minutes)):
            o[f'{tie}_{unit}'] = wmean(hh.x, v, keep & (hh.rc == 1)) - wmean(hh.x, v, keep & (hh.rc == 0))
    return o


def boot(t, hh):
    occ, pos_t = np.unique(t.occ, return_inverse=True)
    pos_h = np.searchsorted(occ, hh.occ)
    rng = np.random.default_rng(1)
    rows = [stats(t, hh, t.weights.values, hh.weights.values)]
    for _ in range(B):
        m = rng.multinomial(len(occ), np.full(len(occ), 1 / len(occ)))
        rows.append(stats(t, hh, t.weights.values * m[pos_t], hh.weights.values * m[pos_h]))
    return pd.DataFrame(rows)


def ci(v):
    return [v[0], v[1:].quantile(.025), v[1:].quantile(.975)]


def main():
    d = sample()
    t = read('who_min.csv').merge(d, on='caseid')
    hh = read('hh_jobs.csv').merge(read('hh_min.csv'), on=['caseid', 'line'], how='left')
    r = boot(t, hh.fillna({'minutes': 0}).merge(d, on='caseid'))

    ties = pd.read_csv(OUT / 'ties.csv', index_col='kind')
    rows = []
    for kind in ('relative', 'friend', 'friend, as recorded'):
        k = kind.split(',')[0]
        for share in ('gC', 'gC_lo', 'gC_hi'):
            g = ties.loc[kind, share]
            ceiling = r[f'on_{k}'] * g * r.rise
            balance = (1 - r['size']) * r[f'on_{k}'] * g / (r['size'] * r[f'rc_{k}'] * (1 - ties.loc[kind, 'gT']))
            rows.append([kind, share, *ci(ceiling), *ci(balance)])
    cols = ['kind', 'share', 'ceiling', 'ceiling_lo', 'ceiling_hi', 'balance', 'balance_lo', 'balance_hi']
    save(pd.DataFrame(rows, columns=cols).round(3), 'cm_itv.csv', index=False)

    r['relative_minus_people'] = r.relative_minutes - r.relative_people
    hh_cols = ['partner_people', 'partner_minutes', 'relative_people', 'relative_minutes', 'relative_minus_people']
    save(pd.DataFrame([ci(r[c]) for c in hh_cols], index=hh_cols, columns=['gap', 'lo', 'hi']).round(3), 'hh_itv.csv')


if __name__ == '__main__':
    main()
