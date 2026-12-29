"""Pilot tests of the fixes suggested by the failure analysis (IEEE paper, reviewer comment 1).

Same development set, 2 x 5 folds and hold-out set as scripts/10_ieee_predictions.py.

  A. Component heads: one model for eGFR < 60 and one for ACR >= 30, combined as p = 1 - (1 - p_eGFR)(1 - p_ACR).
     The label is a union of two criteria with different predictors; a single head mixes them.
  B. Derived features: pulse pressure, mean arterial pressure, anion gap, triglyceride-glucose index, albumin/globulin.
  C. Age-band thresholds for NephroFusion (Youden index within each age band, chosen on development predictions).
  D. Rule-out pathway: adults below the 90%-sensitivity threshold are not tested; all others get a confirmatory
     creatinine and ACR test, which by definition gives the label (test-retest variation is ignored).

A and B are run with XGBoost, and A also with the full NephroFusion pipeline (--nf).

    NTHREADS=1 python scripts/12_ieee_targeted_fixes.py --jobs 11 --nf
"""
import argparse, importlib.util, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('NTHREADS', '1')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from nephrofusion.core import make_tree, ece_score

spec = importlib.util.spec_from_file_location('p10', os.path.join(os.path.dirname(__file__), '10_ieee_predictions.py'))
p10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p10)


def derived(d):
    out = pd.DataFrame(index=d.index)
    out['pulse_pressure'] = d.sbp - d.dbp
    out['map'] = d.dbp + (d.sbp - d.dbp) / 3
    out['anion_gap'] = d.sodium - d.chloride - d.bicarbonate
    out['tyg'] = np.log(d.triglycerides * d.glucose / 2)
    out['ag_ratio'] = d.albumin / d.globulin
    return out


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(thr[np.argmax(tpr - fpr)])


def xgb_job(X, XD, y, ye, ya, tr, te, seed):
    out = {}
    out['XGB single'] = make_tree('XGBoost', seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pe = make_tree('XGBoost', seed).fit(X[tr], ye[tr]).predict_proba(X[te])[:, 1]
    pa = make_tree('XGBoost', seed).fit(X[tr], ya[tr]).predict_proba(X[te])[:, 1]
    out['XGB component heads'] = 1 - (1 - pe) * (1 - pa)
    out['XGB + derived features'] = make_tree('XGBoost', seed).fit(XD[tr], y[tr]).predict_proba(XD[te])[:, 1]
    pe = make_tree('XGBoost', seed).fit(XD[tr], ye[tr]).predict_proba(XD[te])[:, 1]
    pa = make_tree('XGBoost', seed).fit(XD[tr], ya[tr]).predict_proba(XD[te])[:, 1]
    out['XGB heads + derived'] = 1 - (1 - pe) * (1 - pa)
    return te, out


def nf_job(X, ye, ya, tr, te, seed):
    me = p10.fit_nephrofusion(X[tr], ye[tr], seed); ma = p10.fit_nephrofusion(X[tr], ya[tr], seed)
    pe = p10.score(me, X[te])['NephroFusion']; pa = p10.score(ma, X[te])['NephroFusion']
    return te, {'NephroFusion component heads': 1 - (1 - pe) * (1 - pa), 'NF head eGFR': pe, 'NF head ACR': pa}


def evaluate(name, d, p, thr):
    y = d.CKD.values; yh = p >= thr; ck = y == 1
    e, a = d.egfr.values, d.acr.values
    early = ck & (e >= 60) & (a < 300)
    young = ck & (d.age.values < 40)
    # component discrimination: low-eGFR cases against adults without CKD, albuminuria-only cases against adults without CKD
    me = ~ck | (e < 60); ma = ~ck | ((e >= 60) & (a >= 30))
    return dict(model=name, auc=roc_auc_score(y, p), brier=brier_score_loss(y, p), ece=ece_score(y, p), thr=thr,
                sens=yh[ck].mean(), spec=(~yh[~ck]).mean(), flagged=yh.mean(),
                miss_G12A2=(~yh[early]).mean(), n_G12A2=int(early.sum()), miss_age18_39=(~yh[young]).mean(), n_age18_39=int(young.sum()),
                auc_egfr_part=roc_auc_score((e < 60)[me], p[me]), auc_acr_part=roc_auc_score((a >= 30)[ma], p[ma]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/nhanes_2021_2023.csv')
    ap.add_argument('--pred', default='results/ieee_revision/predictions.csv')
    ap.add_argument('--out', default='results/ieee_revision')
    ap.add_argument('--jobs', type=int, default=11)
    ap.add_argument('--nf', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, feats = p10.load(a.data)
    X = d[feats].values.astype(float); XD = np.concatenate([X, derived(d).values], 1)
    y = d.CKD.values; ye = (d.egfr.values < 60).astype(int); ya = (d.acr.values >= 30).astype(int)
    dev, hold = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=p10.HOLDOUT_SEED)
    jobs = [(f'cv{r}', dev[a_], dev[b_], r) for r in range(p10.N_REPEATS)
            for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=r).split(X[dev], y[dev])] + [('holdout', dev, hold, 0)]
    calls = [delayed(xgb_job)(X, XD, y, ye, ya, tr, te, s) for _, tr, te, s in jobs]
    if a.nf: calls += [delayed(nf_job)(X, ye, ya, tr, te, s) for _, tr, te, s in jobs]
    res = Parallel(n_jobs=a.jobs, verbose=5)(calls)
    tags = [j[0] for j in jobs] * (2 if a.nf else 1)
    frames = []
    for tag, (te, probs) in zip(tags, res):
        f = pd.DataFrame({'row': te, 'split': tag})
        for k, v in probs.items(): f[k] = v
        frames.append(f)
    P = pd.concat(frames).groupby(['row', 'split']).first().reset_index()
    names = [c for c in P.columns if c not in ('row', 'split')]
    cv = P[P.split.str.startswith('cv')].groupby('row')[names].mean().reset_index(); cv['split'] = 'dev_oof'
    ho = P[P.split == 'holdout'].copy(); ho['split'] = 'holdout'
    import time
    while not os.path.exists(a.pred):   # scripts/10 may still be running in parallel
        time.sleep(20)
    time.sleep(5)
    base = pd.read_csv(a.pred)[['row', 'split', 'NephroFusion', 'XGBoost']]
    Q = pd.concat([cv, ho]).merge(base, on=['row', 'split']).merge(
        d[['CKD', 'egfr', 'acr', 'age']].reset_index().rename(columns={'index': 'row'}), on='row')
    Q.to_csv(os.path.join(a.out, 'targeted_fix_predictions.csv'), index=False)
    qd, qh = Q[Q.split == 'dev_oof'], Q[Q.split == 'holdout']
    models = ['NephroFusion', 'XGBoost'] + [n for n in names if not n.startswith('NF head')]
    rows = []
    for m in models:
        t = youden(qd.CKD.values, qd[m].values)
        for sp, s in (('dev', qd), ('holdout', qh)):
            r = evaluate(m, s, s[m].values, t); r['split'] = sp; rows.append(r)
    T = pd.DataFrame(rows)
    # pooled AUC within each cross-validation repeat
    rep = P[P.split.str.startswith('cv')].merge(d[['CKD']].reset_index().rename(columns={'index': 'row'}), on='row')
    R = pd.DataFrame([dict(model=m, **{r: roc_auc_score(g.CKD, g[m]) for r, g in rep.groupby('split')}) for m in names])
    # C. age-band thresholds for NephroFusion
    band = lambda s: pd.cut(s.age, [17, 39, 59, 200], labels=['18-39', '40-59', '60+']).astype(str).values
    bd, bh = band(qd), band(qh); tb = {b: youden(qd.CKD.values[bd == b], qd.NephroFusion.values[bd == b]) for b in ('18-39', '40-59', '60+')}
    tg = youden(qd.CKD.values, qd.NephroFusion.values)
    C = []
    for sp, s, bb in (('dev', qd, bd), ('holdout', qh, bh)):
        for rule in ('global', 'age band'):
            thr = np.full(len(s), tg) if rule == 'global' else np.array([tb[b] for b in bb])
            yh = s.NephroFusion.values >= thr; y_ = s.CKD.values == 1
            r = dict(split=sp, rule=rule, sens=yh[y_].mean(), spec=(~yh[~y_]).mean(), flagged=yh.mean())
            for b in ('18-39', '40-59', '60+'):
                m_ = bb == b; r[f'sens_{b}'] = yh[m_ & y_].mean(); r[f'fpr_{b}'] = yh[m_ & ~y_].mean()
            C.append(r)
    C = pd.DataFrame(C)
    # D. rule-out pathway with confirmatory testing
    t_lo = float(np.quantile(qd.NephroFusion[qd.CKD == 1], 0.10)); t_hi = float(np.quantile(qd.NephroFusion[qd.CKD == 0], 0.90))
    Dd = []
    for sp, s in (('dev', qd), ('holdout', qh)):
        p, y_ = s.NephroFusion.values, s.CKD.values == 1
        # (1) model alone at the Youden threshold, (2) test everyone, (3) rule-out: test all with p >= t_lo,
        # (4) three zones: refer p >= t_hi without a test, test the grey zone, rule out p < t_lo
        for strat in ('model alone (Youden)', 'test everyone', 'rule-out, test the rest', 'three zones'):
            if strat == 'model alone (Youden)': pos = p >= tg; tested = np.zeros_like(y_)
            elif strat == 'test everyone': pos = y_.copy(); tested = np.ones_like(y_)
            elif strat == 'rule-out, test the rest': tested = p >= t_lo; pos = tested & y_
            else: tested = (p >= t_lo) & (p < t_hi); pos = (p >= t_hi) | (tested & y_)
            Dd.append(dict(split=sp, strategy=strat, tests_per_100=100 * tested.mean(), sens=pos[y_].mean(), spec=(~pos[~y_]).mean(),
                           missed_per_1000=1000 * (y_ & ~pos).mean(), false_referrals_per_1000=1000 * (~y_ & pos).mean()))
    Dd = pd.DataFrame(Dd)
    T.to_csv(os.path.join(a.out, 'targeted_fixes.csv'), index=False); C.to_csv(os.path.join(a.out, 'age_thresholds.csv'), index=False)
    Dd.to_csv(os.path.join(a.out, 'rule_out_pathway.csv'), index=False); R.to_csv(os.path.join(a.out, 'targeted_fixes_by_repeat.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(T.round(4).to_string()); print(R.round(4).to_string()); print(C.round(4).to_string()); print(Dd.round(3).to_string())
    print('age thresholds', tb, 'global', tg, 'grey zone', t_lo, t_hi)
    json.dump(dict(age_thresholds=tb, global_threshold=tg, grey=[t_lo, t_hi]), open(os.path.join(a.out, 'targeted_fixes_meta.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
