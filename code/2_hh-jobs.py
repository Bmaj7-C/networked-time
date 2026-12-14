'''Employed partners and adult relatives at home, and whether their jobs can be done remotely.'''
import numpy as np
import pandas as pd

from lib import PRO, atus, sample, xwalk


def jobs(ids):
    c = atus('cps', usecols=['TUCASEID', 'TULINENO', 'PULINENO', 'PEIO1OCD', 'PEMLR', 'PESPOUSE', 'PECOHAB', 'HRYEAR4'])
    c = c[c.TUCASEID.isin(ids)]
    c['period'] = np.select([c.HRYEAR4 <= 2010, c.HRYEAR4 <= 2019], ['2003_2010', '2011_2019'], '2020_after')
    return c.merge(xwalk(), on=['PEIO1OCD', 'period'], how='left')


def main():
    c = jobs(set(sample().caseid))
    me = c[c.TULINENO == 1]
    me = me.assign(PULINENO=me.PESPOUSE.where(me.PESPOUSE > 0, me.PECOHAB))[['TUCASEID', 'PULINENO']]
    ro = atus('rost').query('TERRP >= 22 and TERRP <= 26 and TEAGE >= 18')[['TUCASEID', 'TULINENO']]
    m = pd.concat([c.merge(me, on=['TUCASEID', 'PULINENO']).assign(tie='partner'),
                   c.merge(ro, on=['TUCASEID', 'TULINENO']).assign(tie='relative')])
    m = m[m.PEMLR.isin([1, 2])].dropna(subset=['wfh'])
    m = m.assign(x=(m.wfh >= .75) * 1).rename(columns={'TUCASEID': 'caseid', 'TULINENO': 'line', 'PEIO1OCD': 'job'})
    m[['caseid', 'line', 'tie', 'x', 'job']].to_csv(PRO / 'hh_jobs.csv', index=False)
    print(m.tie.value_counts().to_dict())


if __name__ == '__main__':
    main()
