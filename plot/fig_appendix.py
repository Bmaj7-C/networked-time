'''Appendix figures: effects by year, household sorting, and time with friends measured 16 ways.'''
import pandas as pd

from style import BLUE, GREY, INK, OUT, letter, plt, save

TITLES = {'coworker': 'With co-workers', 'alone': 'Alone', 'friend': 'With friends'}
FRIEND = [
    'Days with a friend',
    ('study', 'Socializing, wholly within 5\u201310 pm (Emanuel et al.)'),
    ('soc_overlap', 'Socializing, overlapping 5\u201310 pm'),
    ('soc_cross5', 'Socializing, across 5 pm'),
    ('soc_cross10', 'Socializing, across 10 pm'),
    ('soc_any', 'Socializing, any time'),
    ('all_inside', 'Any activity, wholly within 5\u201310 pm'),
    ('all_overlap', 'Any activity, overlapping 5\u201310 pm'),
    ('all_cross5', 'Any activity, across 5 pm'),
    ('all_cross10', 'Any activity, across 10 pm'),
    ('all_any', 'Any activity, any time'),
    '',
    'Time with a friend',
    ('min_soc_eve', 'Minutes socializing, 5\u201310 pm'),
    ('min_soc', 'Minutes socializing, whole day'),
    ('min_other', 'Minutes in other activities, whole day'),
    ('friend', 'Minutes, whole day'),
    ('min_3to5', 'Minutes, 3\u20135 pm'),
    ('episodes', 'Episodes')]


def by_year():
    t = pd.read_csv(OUT / 'did_year.csv')
    t['x'] = t.year.rank(method='dense') - 1
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={'wspace': .3})
    for ax, (y, title), s in zip(axes, TITLES.items(), 'abc'):
        d = t[t.outcome == y]
        ax.errorbar(d.x, d.pct, [d.pct - d.lo, d.hi - d.pct], fmt='o', color=BLUE)
        ax.axhline(0, color=GREY, lw=.8)
        ax.axvline(8.5, color=GREY, lw=.8, ls=':')
        ax.set_xticks([0, 4, 8, 11], [2011, 2015, 2019, 2024])
        ax.set_title(title, loc='left', fontsize=18, pad=10)
        letter(ax, s)
    axes[0].set_ylabel('Change per 10-point increase\nin remote workdays (%)')
    save(fig, 'figA1_year')


def household():
    h = pd.read_csv(OUT / 'hh_itv.csv', index_col=0)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for unit, color, y in [('people', GREY, [1.12, .12]), ('minutes', BLUE, [.88, -.12])]:
        d = h.loc[[f'partner_{unit}', f'relative_{unit}']]
        ax.errorbar(d.gap, y, xerr=[d.gap - d.lo, d.hi - d.gap], fmt='o', color=color, label=f'Counted in {unit}')
    ax.set_yticks([1, 0], ['Partner', 'Adult relative'])
    ax.set_ylim(-.5, 1.5)
    ax.set_xlim(0, .3)
    ax.set_xlabel('Gap in share of members in remote-capable jobs')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2)
    save(fig, 'figA2_household')


def friend():
    t = pd.read_csv(OUT / 'friend.csv', index_col='outcome')
    fig, ax = plt.subplots(figsize=(8, 9))
    ticks, names = [], []
    for i, row in enumerate(FRIEND):
        if isinstance(row, str):
            ax.text(-.02, -i, row, transform=ax.get_yaxis_transform(), ha='right', va='center', fontweight='bold')
            continue
        y, name = row
        r = t.loc[y]
        ax.errorbar(r.pct, -i, xerr=[[r.pct - r.lo], [r.hi - r.pct]], fmt='o', color=BLUE if y == 'study' else INK)
        ticks.append(-i)
        names.append(name)
    ax.axvline(0, color=GREY, lw=.8)
    ax.set_yticks(ticks, names)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Change per 10-point increase in remote workdays (%)')
    save(fig, 'figA3_friend')


if __name__ == '__main__':
    by_year()
    household()
    friend()
