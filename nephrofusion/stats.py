"""Statistics used in the analysis: fast AUROC, bootstrap intervals, paired differences, pooling, multiplicity."""
import numpy as np
from scipy.stats import rankdata, norm


def auc(y, p, w=None):
    y = np.asarray(y); p = np.asarray(p)
    if w is None:
        n1 = y.sum(); n0 = len(y) - n1
        if n1 == 0 or n0 == 0: return np.nan
        r = rankdata(p); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p, sample_weight=w)


def brier(y, p): return float(np.mean((p - y) ** 2))


def ece(y, p, bins=10):
    """Equal-mass expected calibration error."""
    o = np.argsort(p); y = np.asarray(y)[o]; p = np.asarray(p)[o]; n = len(y); e = 0.0
    for idx in np.array_split(np.arange(n), bins):
        e += len(idx) / n * abs(y[idx].mean() - p[idx].mean())
    return float(e)


def calib_slope_intercept(y, p):
    """Slope and intercept of logistic recalibration on the logit scale."""
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    # intercept at slope 1 (calibration-in-the-large) as well
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def boot_idx(y, B, rng):
    """Stratified bootstrap indices (keeps class counts), shape (B, n)."""
    y = np.asarray(y); i1 = np.where(y == 1)[0]; i0 = np.where(y == 0)[0]
    out = np.empty((B, len(y)), dtype=np.int32)
    for b in range(B):
        out[b] = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
    return out


def boot_auc(y, P, B=500, seed=0):
    """P: dict name -> scores. Returns point, lo, hi per name and the matrix of bootstrap AUCs (paired across names)."""
    rng = np.random.RandomState(seed); y = np.asarray(y); idx = boot_idx(y, B, rng)
    res = {}; boots = {}
    for k, p in P.items():
        p = np.asarray(p); b = np.array([auc(y[i], p[i]) for i in idx]); boots[k] = b
        res[k] = (auc(y, p), *np.percentile(b, [2.5, 97.5]))
    return res, boots


def diff_ci(b1, b2, point):
    """Paired bootstrap difference: point estimate with percentile interval and a two-sided bootstrap p value."""
    d = b1 - b2; lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean()); p = max(p, 1 / (len(d) + 1))
    return point, lo, hi, min(p, 1.0)


def delong_var(y, p):
    """Variance of AUC by the DeLong structural components (single model)."""
    y = np.asarray(y); p = np.asarray(p); pos, neg = p[y == 1], p[y == 0]; m, n = len(pos), len(neg)
    r_all = rankdata(np.concatenate([pos, neg])); r_pos = rankdata(pos); r_neg = rankdata(neg)
    v10 = (r_all[:m] - r_pos) / n; v01 = 1 - (r_all[m:] - r_neg) / m
    return v10, v01


def delong_test(y, p1, p2):
    """Two-sided DeLong test for two correlated AUCs. Returns (auc1, auc2, z, p)."""
    a1, a2 = auc(y, p1), auc(y, p2)
    v10a, v01a = delong_var(y, p1); v10b, v01b = delong_var(y, p2)
    m, n = len(v10a), len(v01a)
    s10 = np.cov(np.vstack([v10a, v10b])); s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (a1 - a2) / np.sqrt(max(var, 1e-12)); return a1, a2, z, 2 * (1 - norm.cdf(abs(z)))


def random_effects(est, se):
    """DerSimonian-Laird pooling. Returns pooled, se, tau2, I2."""
    est = np.asarray(est, float); se = np.asarray(se, float); w = 1 / se ** 2
    fe = (w * est).sum() / w.sum(); q = (w * (est - fe) ** 2).sum(); k = len(est)
    c = w.sum() - (w ** 2).sum() / w.sum(); tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2); pooled = (ws * est).sum() / ws.sum()
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return pooled, np.sqrt(1 / ws.sum()), tau2, i2


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
