"""Per-patient predictions for the failure analysis of the IEEE NephroFusion paper (NHANES 2021-2023 cohort).

Protocol of the paper: cycle L (5,516 adults), a stratified 20% hold-out set (random_state 2026, 1,104 adults) that is
used once, and 2 x 5 stratified cross-validation on the 4,412 development adults. NephroFusion is the first version
of the hybrid: six experts, a gate on the scaled inputs trained on inner five-fold out-of-fold logits (16 hidden units,
lambda 0.05), temperature scaling, and experts refitted on the whole training fold (nephrofusion.core).

Output: results/ieee_revision/predictions.csv with one row per patient and split, the audit columns (eGFR, ACR, which
are never model inputs), and the predicted probability of every model.

    NTHREADS=1 python scripts/10_ieee_predictions.py --jobs 11
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('NTHREADS', '1')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, StratifiedKFold
from nephrofusion.core import Fitted, EXPERTS, fit_gate, gate_apply, fit_temperature, sigmoid

DROP = ['CKD', 'cycle', 'race', 'weight', 'egfr', 'scr', 'acr', 'SEQN']
EXTRA = ['LogReg']
HOLDOUT_SEED, N_REPEATS = 2026, 2


def load(path):
    d = pd.read_csv(path)
    d = d[d.cycle == 'L'].reset_index(drop=True)
    feats = [c for c in d.columns if c not in DROP]
    return d, feats


def fit_nephrofusion(X, y, seed):
    """Gate trained on inner out-of-fold expert logits, then temperature; experts refitted on all of X."""
    Z = np.zeros((len(y), len(EXPERTS)))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        f = Fitted().fit(X[a], y[a], 'nhanes', seed, EXPERTS)
        for j, nm in enumerate(EXPERTS):
            Z[b, j] = f.logit(X[b], nm)
    full = Fitted().fit(X, y, 'nhanes', seed, EXPERTS + EXTRA)
    Xs = full.prep.transform(X)[0]
    g = fit_gate(Z, Xs, y, seed)
    z, _ = gate_apply(g, Z, Xs)
    return full, g, fit_temperature(z, y)


def score(model, X):
    full, g, T = model
    Z = np.stack([full.logit(X, nm) for nm in EXPERTS], 1)
    z, _ = gate_apply(g, Z, full.prep.transform(X)[0])
    out = {nm: full.predict(X, nm) for nm in EXPERTS + EXTRA}
    out['NephroFusion'] = sigmoid(z / T)
    out['Mean'] = sigmoid(Z.mean(1))
    return out


def run_job(X, y, tr, te, seed):
    model = fit_nephrofusion(X[tr], y[tr], seed)
    return te, score(model, X[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/nhanes_2021_2023.csv')
    ap.add_argument('--out', default='results/ieee_revision')
    ap.add_argument('--jobs', type=int, default=11)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, feats = load(a.data)
    X = d[feats].values.astype(float); y = d.CKD.values
    dev, hold = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=HOLDOUT_SEED)
    print(f'{len(d)} adults, {len(feats)} inputs; development {len(dev)} ({y[dev].sum()} CKD), hold-out {len(hold)} ({y[hold].sum()} CKD)', flush=True)

    jobs = []   # (tag, train idx, test idx, seed)
    for r in range(N_REPEATS):
        for k, (a_, b_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(X[dev], y[dev])):
            jobs.append((f'cv{r}', dev[a_], dev[b_], r))
    jobs.append(('holdout', dev, hold, 0))
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_job)(X, y, tr, te, s) for _, tr, te, s in jobs)

    names = list(res[0][1])
    frames = []
    for (tag, _, _, _), (te, probs) in zip(jobs, res):
        f = pd.DataFrame({'row': te, 'split': tag})
        for nm in names:
            f[nm] = probs[nm]
        frames.append(f)
    P = pd.concat(frames, ignore_index=True)
    # one row per patient: development patients get the mean of their two out-of-fold predictions
    cv = P[P.split.str.startswith('cv')].groupby('row')[names].mean().reset_index(); cv['split'] = 'dev_oof'
    ho = P[P.split == 'holdout'].copy(); ho['split'] = 'holdout'
    out = pd.concat([cv, ho], ignore_index=True).sort_values(['split', 'row'])
    audit = d[['SEQN', 'CKD', 'egfr', 'acr', 'race', 'weight'] + feats].reset_index().rename(columns={'index': 'row'})
    audit['n_missing'] = d[feats].isna().sum(1).values
    out = out.merge(audit, on='row', how='left')
    out.to_csv(os.path.join(a.out, 'predictions.csv'), index=False)
    # per-repeat out-of-fold predictions, for fold-level metrics
    P.to_csv(os.path.join(a.out, 'predictions_by_repeat.csv'), index=False)
    from sklearn.metrics import roc_auc_score
    for sp in ('dev_oof', 'holdout'):
        s = out[out.split == sp]
        print(sp, {nm: round(roc_auc_score(s.CKD, s[nm]), 4) for nm in names}, flush=True)
    for r in range(N_REPEATS):
        s = P[P.split == f'cv{r}'].merge(audit[['row', 'CKD']], on='row')
        print(f'cv{r} pooled', {nm: round(roc_auc_score(s.CKD, s[nm]), 4) for nm in names}, flush=True)


if __name__ == '__main__':
    main()
