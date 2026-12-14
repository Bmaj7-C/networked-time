'''Paths, readers and diary samples.'''
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # data and outputs sit next to the repo
DATA, PRO, OUT = ROOT / 'data', ROOT / 'pro', ROOT / 'out'
for d in (DATA, PRO, OUT):
    d.mkdir(exist_ok=True)

# census major occupation groups (TRDTOCC1)
GROUPS = {1: 'Management', 2: 'Business, finance', 3: 'Computer, math', 4: 'Architecture, engineering', 5: 'Science',
          6: 'Community, social service', 7: 'Legal', 8: 'Education', 9: 'Arts, media', 10: 'Health practitioners',
          11: 'Health support', 12: 'Protective service', 13: 'Food service', 14: 'Cleaning, maintenance',
          15: 'Personal care', 16: 'Sales', 17: 'Office, administrative', 18: 'Farming', 19: 'Construction',
          20: 'Repair', 21: 'Production', 22: 'Transport'}
CTL = ['gender', 'age', 'age2', 'age3', 'general_race', 'marst_general', 'parental_status', 'educ_level']


def atus(f, **kw):
    with zipfile.ZipFile(DATA / f'atus/atus{f}-0324.zip') as z:
        return pd.read_csv(z.open(f'atus{f}_0324.dat'), dtype={'TUCASEID': str}, **kw)


def study(f, **kw):
    with zipfile.ZipFile(DATA / 'replication_Home_Alone_de-id.zip') as z:
        return pd.read_csv(z.open(f'replication_Home_Alone de-id/{f}'), **kw)


def gss(cols):
    with zipfile.ZipFile(DATA / 'gss2018.zip') as z:
        return pd.read_stata(z.open('GSS2018.dta'), columns=cols, convert_categoricals=False)


def read(f):
    return pd.read_csv(PRO / f, dtype={'caseid': str})


def xwalk():
    '''Remote-work index by occupation (Dingel and Neiman 2020).'''
    x = study('data/int/teleworking_from_soc.csv')
    return x.rename(columns={'occ': 'PEIO1OCD', 'wfh_index_from_soc': 'wfh'})[['PEIO1OCD', 'period', 'wfh']]


def partner():
    '''Job group and work status of each respondent's partner.'''
    c = atus('cps', usecols=['TUCASEID', 'TULINENO', 'PULINENO', 'PESPOUSE', 'PECOHAB', 'PRDTOCC1', 'PEMLR'])
    me = c[c.TULINENO == 1]
    me = me.assign(PULINENO=me.PESPOUSE.where(me.PESPOUSE > 0, me.PECOHAB))[['TUCASEID', 'PULINENO']]
    p = me[me.PULINENO > 0].merge(c, on=['TUCASEID', 'PULINENO']).drop_duplicates('TUCASEID')
    return p.rename(columns={'TUCASEID': 'caseid', 'PRDTOCC1': 'p_grp', 'PEMLR': 'p_mlr'})[['caseid', 'p_grp', 'p_mlr']]


def diaries():
    '''Weekday diaries, 2011-2019 and 2022-2024, with job groups of respondent and partner.'''
    d = read('person.csv')
    d = d[d.weekday & ~d.year.isin([2020, 2021])]
    r = atus('resp', usecols=['TUCASEID', 'TRDTOCC1', 'TRSPPRES']).rename(columns={'TUCASEID': 'caseid'})
    d = d.merge(r, on='caseid', how='left').merge(partner(), on='caseid', how='left')
    ru = d.recently_unemployed == 1   # last job counts
    d['wfh'] = d.wfh_index_from_soc.where(~ru, d.wfh_index_from_soc_cps)
    d['occ'] = d.occ.where(~ru, d.occ_cps8)
    d['og'] = np.where((d.TRDTOCC1 > 0) & d.wfh_index_from_soc.notna(), d.TRDTOCC1, 0)   # own job group, 0 none
    d['has_p'] = d.TRSPPRES.isin([1, 2]) & d.p_mlr.notna()
    d['pg'] = np.where(d.has_p & d.p_grp.between(1, 22) & d.p_mlr.isin([1, 2]), d.p_grp, 0)   # partner's
    d['rc'] = (d.wfh >= .75) * 1
    d['post'] = d.post * 1
    d['late'] = (d.year >= 2015) * 1
    d['remote'] = d.all_work_remote * 1
    d['alone'] = 60 * d.hours_alone
    d['workday'] = (d.og > 0) & (d.hours_worked >= 4)
    return d.astype({'og': int, 'pg': int})


def sample():
    '''Diaries whose occupation has a remote-work index.'''
    return diaries().dropna(subset=['wfh'])[['caseid', 'occ', 'post', 'rc', 'weights', 'remote']]


def wmeans(d, cols, by, w='weights'):
    return d[cols].mul(d[w], axis=0).groupby([d[b] for b in by]).sum().div(d.groupby(by)[w].sum(), axis=0)


def save(df, f, **kw):
    df.to_csv(OUT / f, **kw)
    print(f)

