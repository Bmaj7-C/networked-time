'''Figures 1-4.'''
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style import BLUE, GREY, INK, OUT, RED, letter, plt, save

YLABELS = {'remote': 'Workdays fully remote (%)', 'coworker': 'Minutes with co-workers',
           'friend': 'Minutes with friends'}
TITLES = {'coworker': 'With co-workers', 'alone': 'Alone', 'friend': 'With friends'}

# Figure 2: r is the worker whose job goes remote
ONSITE = {'a': (0, 3), 'b': (-1, 1.8), 'c': (.2, .6), 'd': (-1.2, -.4), 'e': (.1, -1.3), 'p': (1.3, 1.2)}
REMOTE = {'r': (3, 1.4), 'f': (4.2, 2.8), 'g': (4.4, .4), 'h': (3.2, -.9), 'k': (4.6, -1.6), 'm': (2.4, 3.2)}
POS = ONSITE | REMOTE
TIES = {'g': 'coworker', 'h': 'coworker', 'p': 'partner', 'f': 'friend', 'b': 'friend'}
OTHER = ['ab', 'bc', 'cd', 'de', 'ac', 'fg', 'gk', 'hk', 'fm', 'ce', 'eh', 'am']
LOOK = {'partner': (BLUE, '-', 'Partner, more time'), 'coworker': (RED, ':', 'Co-worker, less time'),
        'friend': ('#6b6a66', '--', 'Friend, no change')}

# Figure 3: named job groups and where their names go
NAMES = {19: 'Construction', 8: 'Education', 1: 'Management', 3: 'Computer, math'}
LABELS = {
    'coworker': {19: (3, 14, 'left'), 8: (4, -46, 'left'), 1: (23, -14, 'left'), 3: (41, -78, 'right')},
    'alone': {19: (-1, 41, 'left'), 8: (5, -12, 'left'), 1: (23, 6, 'left'), 3: (37, 53, 'right')},
    'friend': {19: (-1, 6, 'left'), 8: (5, -76, 'left'), 1: (24, -74, 'left'), 3: (41.5, -12, 'right')}}


def trend():
    t = pd.read_csv(OUT / 'trends.csv')
    t['x'] = t.year.rank(method='dense') - 1
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={'wspace': .32})
    for ax, (y, ylabel), s in zip(axes, YLABELS.items(), 'abc'):
        for rc, color, name in [(1, BLUE, 'Remote-capable'), (0, GREY, 'On-site')]:
            d = t[t.rc == rc]
            ax.plot(d.x[d.year < 2020], d[y][d.year < 2020], 'o-', color=color, label=name)
            ax.plot(d.x[d.year > 2020], d[y][d.year > 2020], 'o-', color=color)
        ax.axvline(8.5, color=GREY, lw=.8, ls=':')
        ax.set_xticks([0, 4, 8, 11], [2011, 2015, 2019, 2024])
        ax.set_ylim(0)
        ax.set_ylabel(ylabel)
        letter(ax, s)
    axes[0].legend(loc='upper left')
    save(fig, 'fig1_trends')


def draw(ax, ring):
    for u, v in OTHER:
        ax.plot(*zip(POS[u], POS[v]), color='#d9d8d3', lw=1.5, zorder=1)
    for v, kind in TIES.items():
        color, ls, _ = LOOK[kind]
        ax.plot(*zip(POS['r'], POS[v]), color=color, ls=ls, lw=4)
    ax.scatter(*zip(*ONSITE.values()), s=500, color=GREY, zorder=3)
    ax.scatter(*zip(*REMOTE.values()), s=500, color=BLUE, zorder=3)
    ax.scatter(*zip(*[POS[n] for n in ring]), s=1100, fc='none', ec=INK, lw=2.5, zorder=4)
    ax.text(0, -2.4, 'On-site jobs', ha='center', fontsize=18)
    ax.text(3.6, -2.4, 'Remote-capable jobs', ha='center', fontsize=18)
    ax.set_aspect('equal')
    ax.axis('off')


def network():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
    draw(axes[0], ['r'])
    draw(axes[1], list(TIES))
    for ax, title, s in zip(axes, ['Own end: direct effect', 'Other end: spillover'], 'ab'):
        ax.set_title(title, loc='left', fontsize=20, pad=12)
        letter(ax, s)
    lines = [Line2D([], [], color=color, ls=ls, lw=4) for color, ls, _ in LOOK.values()]
    fig.legend(lines, [label for *_, label in LOOK.values()], loc='upper center', bbox_to_anchor=(.5, .06),
               ncol=3, fontsize=18, handlelength=2.5)
    save(fig, 'fig2_network')


def fit(rise, change, w, pct, x):
    x0, y0 = np.average(rise, weights=w), np.average(change, weights=w)
    return 100 * ((1 + y0 / 100) * (1 + pct / 100) ** ((x - x0) / 10) - 1)


def groups():
    g = pd.read_csv(OUT / 'did_groups.csv', index_col='og')
    pct = pd.read_csv(OUT / 'did.csv', index_col='outcome').pct
    size = g.diaries / 12
    x = np.linspace(0, g.rise.max(), 50)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True, gridspec_kw={'wspace': .12})
    for ax, (y, title), s in zip(axes, TITLES.items(), 'abc'):
        ax.scatter(g.rise, g[y], s=size, color=GREY, alpha=.55, lw=0)
        ax.plot(x, fit(g.rise, g[y], g.diaries, pct[y], x), color=BLUE, lw=3)
        ax.axhline(0, color=GREY, lw=.8)
        for og, (tx, ty, ha) in LABELS[y].items():
            xy = g.rise[og], g[y][og]
            ax.scatter(*xy, s=size[og], fc='none', ec=INK, lw=2, zorder=3)
            ax.annotate(NAMES[og], xy, (tx, ty), fontsize=16, ha=ha, va='center', bbox=dict(fc='none', ec='none'),
                        arrowprops=dict(arrowstyle='-', lw=.8, shrinkB=np.sqrt(size[og]) / 2 + 1))
        ax.set_title(title, loc='left', fontsize=24, pad=10)
        ax.set_xticks([0, 20, 40])
        ax.tick_params(labelsize=20)
        letter(ax, s)
    keys = [plt.scatter([], [], s=n / 12, color=GREY, alpha=.55, lw=0) for n in (1000, 3000)]
    fig.legend(keys, ['Job group, 1,000 diaries', 'Job group, 3,000 diaries'], loc='upper center',
               bbox_to_anchor=(.5, -.035), ncol=2, fontsize=20)
    axes[0].set_ylabel('Change in time (%)', fontsize=24)
    axes[0].set_yticks([-80, -40, 0, 40])
    axes[1].set_xlabel('Increase in remote workdays (percentage points)', fontsize=24, labelpad=10)
    save(fig, 'fig3_groups')


def partner():
    t = pd.read_csv(OUT / 'partner_year.csv')
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(x - .13, t.own, 1.96 * t.own_se, fmt='o', color=BLUE, label='Own job group')
    ax.errorbar(x + .13, t.partner, 1.96 * t.partner_se, fmt='o', color=GREY, label="Partner's job group")
    ax.axhline(0, color=GREY, lw=.8)
    ax.axvline(8.5, color=GREY, lw=.8, ls=':')
    ax.set_xticks([0, 2, 4, 6, 8, 9, 11], [2011, 2013, 2015, 2017, 2019, 2022, 2024])
    ax.set_yticks([-10, 0, 10, 20])
    ax.set_ylabel('Minutes with partner at home')
    ax.legend(loc='upper left')
    save(fig, 'fig4_partner')


if __name__ == '__main__':
    trend()
    network()
    groups()
    partner()
