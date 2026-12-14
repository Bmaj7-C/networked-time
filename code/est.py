'''Estimators.'''
import numpy as np
import pandas as pd


def glm(X, y, w, log=True):
    '''Weighted Poisson or least squares; coefficients, bread, scores.'''
    mu = (y + np.average(y, weights=w)) / 2 if log else y
    b = np.zeros(X.shape[1])
    for _ in range(100 if log else 1):
        W = w * mu if log else w
        z = np.log(mu) + (y - mu) / mu if log else y
        new = np.linalg.pinv((X * W[:, None]).T @ X) @ (X * W[:, None]).T @ z
        mu = np.exp(X @ new) if log else X @ new
        if np.abs(new - b).max() < 1e-12:
            break
        b = new
    bread = np.linalg.pinv((X * (w * mu if log else w)[:, None]).T @ X)
    scores = X * (w * (y - mu))[:, None]
    return new, bread, scores


def vcov(bread, scores, *keys):
    '''Cluster-robust covariance, one- or two-way.'''
    def meat(k):
        m = pd.DataFrame(scores).groupby(k).sum().values
        return len(m) / (len(m) - 1) * m.T @ m
    if len(keys) == 1:
        return bread @ meat(keys[0]) @ bread
    a, b = keys
    return bread @ (meat(a) + meat(b) - meat(a * 1000 + b)) @ bread


def cells(x, y, period='post'):
    '''Weighted outcome sums by job group and period.'''
    x = x.assign(wy=x.weights * x[y])
    c = x.groupby(['og', period]).agg(w=('weights', 'sum'), wy=('wy', 'sum')).reset_index()
    c = c.rename(columns={period: 't'})
    return c[c.groupby('og').wy.transform('sum') > 0]


def dose(c, rise, log=True):
    '''Change per 10 points of a group's rise in remote work, clustered by group.'''
    X = np.column_stack([pd.get_dummies(c.og), c.t, c.t * c.og.map(rise) / 10]).astype(float)
    b, bread, scores = glm(X, (c.wy / c.w).values, c.w.values, log)
    return b[-1], np.sqrt(vcov(bread, scores, c.og.values)[-1, -1])


def pct(b):
    return 100 * np.expm1(b)
