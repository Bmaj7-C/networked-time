'''Rise in fully remote workdays by job group; by year and group: remote share, minutes with co-workers and friends.'''
from lib import PRO, diaries, read, save, wmeans


def main():
    d = diaries()
    t = wmeans(d[d.workday], ['remote'], ['og', 'post']).remote.unstack()
    r = (100 * (t[1] - t[0])).rename('rise')
    r.to_csv(PRO / 'rise.csv')
    w = d[d.workday].dropna(subset=['wfh'])
    t = wmeans(d.dropna(subset=['wfh']).merge(read('who_min.csv'), on='caseid'), ['coworker', 'friend'], ['year', 'rc'])
    t['remote'] = 100 * wmeans(w, ['remote'], ['year', 'rc']).remote
    save(t.round(2), 'trends.csv')
    print(r.round(1).agg(['min', 'median', 'max']).to_dict())


if __name__ == '__main__':
    main()
