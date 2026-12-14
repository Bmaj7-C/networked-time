'''Two-group design of Emanuel, Harrington and Pallais (2026): remote-capable against other occupations.'''
import numpy as np
import pandas as pd

from est import glm, pct, vcov
from lib import CTL, diaries, read, save

Y = ['coworker', 'alone', 'household', 'partner', 'relative', 'friend', 'acquaintance', 'social',
     'work_day', 'home_day', 'free', 'partner_home']
CAT = ['gender', 'general_race', 'marst_general', 'parental_status', 'educ_level']


def effect(s, y):
    age = (s.age.values - 45) / 10
    X = np.column_stack([np.ones(len(s)), s.post, s.rc, age, age ** 2, age ** 3,
                         pd.get_dummies(s[CAT].astype(str), drop_first=True), s.post * s.rc]).astype(float)
    b, bread, scores = glm(X, s[y].values, (s.weights / s.weights.mean()).values)
    se = np.sqrt(vcov(bread, scores, s.occ.values)[-1, -1])
    return dict(outcome=y, pct=pct(b[-1]), lo=pct(b[-1] - 1.96 * se), hi=pct(b[-1] + 1.96 * se), n=len(s),
                clusters=s.occ.nunique(), se=100 * np.exp(b[-1]) * se)


def main():
    s = diaries().merge(read('who_min.csv'), on='caseid').dropna(subset=['wfh', *CTL])
    save(pd.DataFrame([effect(s, y) for y in Y]).set_index('outcome').round(3), 'did_2g.csv')


if __name__ == '__main__':
    main()
