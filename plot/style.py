'''Shared figure style.'''
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT, FIG = ROOT / 'out', ROOT / 'fig'
FIG.mkdir(exist_ok=True)

INK, GREY, BLUE, RED = '#0b0b0b', '#8a8984', '#2a78d6', '#e34948'

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
    'legend.fontsize': 15, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 2, 'lines.markersize': 7, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})


def letter(ax, s):
    ax.text(-.12, 1.04, s, transform=ax.transAxes, fontsize=20, fontweight='bold', va='bottom')


def save(fig, name):
    fig.savefig(FIG / f'{name}.png')
    fig.savefig(FIG / f'{name}.pdf')
