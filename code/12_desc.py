'''Diaries by group and period: counts, share of workdays fully remote, minutes by kind of company.'''
from lib import diaries, read, save, wmeans

COLS = ['coworker', 'alone', 'partner', 'relative', 'friend', 'acquaintance']


def main():
    d = diaries().merge(read('who_min.csv'), on='caseid').dropna(subset=['wfh'])
    t = wmeans(d, COLS, ['rc', 'post'])
    t['remote'] = 100 * wmeans(d[d.workday], ['remote'], ['rc', 'post']).remote
    t['diaries'] = d.groupby(['rc', 'post']).size()
    save(t.round(3), 'desc.csv')


if __name__ == '__main__':
    main()
