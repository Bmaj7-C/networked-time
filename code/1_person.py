'''Add ATUS case ids to the person file of Emanuel, Harrington and Pallais (2026), matching rows on
year, month, weight, weekday, age and sex.'''
import numpy as np

from lib import PRO, atus, study

DAY = np.array(['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'])


def main():
    p = study('data/clean/atus_person_alldays.csv', dtype=str, keep_default_na=False)
    r = atus('resp', usecols=['TUCASEID', 'TUYEAR', 'TUMONTH', 'TUDIARYDAY', 'TUFNWGTP', 'TU20FWGT'])
    r = r[r.TUYEAR >= 2011].sort_values(['TUYEAR', 'TUMONTH', 'TUCASEID']).reset_index(drop=True)
    me = atus('rost').query('TULINENO == 1').set_index('TUCASEID').reindex(r.TUCASEID)
    w = np.where(r.TUYEAR == 2020, r.TU20FWGT, r.TUFNWGTP)
    assert len(p) == len(r)
    assert (p.year.astype(int).values == r.TUYEAR.values).all()
    assert (p.month.astype(int).values == r.TUMONTH.values).all()
    assert (p.weights.astype(float).values == w).all()
    assert (p.day_week.values == DAY[r.TUDIARYDAY.values - 1]).all()
    assert (p.age.astype(int).values == me.TEAGE.values).all()
    assert (p.gender.astype(int).values == me.TESEX.values).all()
    p.insert(0, 'caseid', r.TUCASEID.values)
    p.to_csv(PRO / 'person.csv', index=False)
    print(len(p), 'diaries')


if __name__ == '__main__':
    main()
