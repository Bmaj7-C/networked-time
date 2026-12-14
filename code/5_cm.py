'''Minutes between on-site and remote-capable workers by kind of tie, before 2020, and the minutes remote days
can reach.'''
import pandas as pd

from lib import OUT, read, sample, save, wmeans

KINDS = ['partner', 'relative', 'friend', 'acquaintance']


def household(d):
    '''Share of household members in remote-capable jobs, by people and by minutes.'''
    h = read('hh_jobs.csv').merge(read('hh_min.csv'), on=['caseid', 'line'], how='left')
    h = h.fillna({'minutes': 0}).merge(d, on='caseid')
    h['weighted_minutes'] = h.weights * h.minutes
    by = ['tie', 'post', 'rc']
    people = wmeans(h, ['x'], by).x
    minutes = wmeans(h, ['x'], by, w='weighted_minutes').x
    return pd.DataFrame({'people': people, 'minutes': minutes})


def main():
    d = sample()
    hh = household(d)
    save(hh, 'hh.csv')

    t = read('who_min.csv').merge(d, on='caseid')
    pre = t[t.post == 0]
    minutes = wmeans(pre, KINDS, ['rc']).T
    share = pd.read_csv(OUT / 'ties.csv', index_col='kind').loc[['relative', 'friend', 'acquaintance'], ['gC', 'gT']]
    share.loc['partner'] = hh.people['partner', 0].values

    m = pd.DataFrame(index=KINDS)
    m['min_on'], m['min_rc'] = minutes[0], minutes[1]
    m['share_on'], m['share_rc'] = share.gC, share.gT
    m['on_rc'] = m.min_on * m.share_on
    m['on_on'] = m.min_on - m.on_rc
    m['rc_rc'] = m.min_rc * m.share_rc
    m['rc_on'] = m.min_rc - m.rc_rc

    # minutes out should equal minutes back
    size = pre.groupby('rc').weights.sum() / pre.weights.sum()
    m['balance'] = size[0] * m.on_rc / (size[1] * m.rc_on)
    m['rc_size'] = size[1]

    # ceiling: minutes on their remote days
    remote = wmeans(t[t.rc == 1], ['remote'], ['post']).remote
    m['ceiling'] = m.on_rc * (remote[1] - remote[0])
    change = wmeans(t[t.rc == 0], KINDS, ['post'])
    m['onsite_change'] = change.loc[1] - change.loc[0]
    # worst case, % per 10 points: on-site workers lose all time with remote-capable people on their remote days
    m['bound'] = -100 * m.on_rc * .10 / m.min_on
    save(m.round(3), 'cm.csv')


if __name__ == '__main__':
    main()
