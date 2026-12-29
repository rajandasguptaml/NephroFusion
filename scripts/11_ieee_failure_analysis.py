"""Failure-case analysis of NephroFusion on the NHANES 2021-2023 cohort (IEEE paper, reviewer comment 1).

Reads results/ieee_revision/predictions.csv (scripts/10_ieee_predictions.py). Thresholds are chosen on the
development out-of-fold predictions only and then applied to the untouched hold-out set.

  * operating threshold: Youden index of each model on the development predictions;
  * grey zone: risk between the threshold that keeps 90% sensitivity and the one that keeps 90% specificity;
  * early CKD: KDIGO G and A categories from the audit columns eGFR and ACR (never model inputs);
  * borderline subjects: label near the KDIGO cut-offs, or risk inside the grey zone.

    python scripts/11_ieee_failure_analysis.py

Output: tables in results/ieee_revision/ and Figure 3 of the paper (figures/figure3_failure_analysis.png).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

CMP = ['NephroFusion', 'XGBoost', 'CatBoost', 'RenalFormer', 'LogReg']
LABEL = {'NephroFusion': 'NephroFusion', 'XGBoost': 'XGBoost', 'CatBoost': 'CatBoost', 'RenalFormer': 'RenalFormer',
         'LogReg': 'LogReg', 'RandomForest': 'Random Forest', 'Mean': 'Mean of experts'}
GROUPS = ['G1-2 A2', 'G1-2 A3', 'G3a A1', 'G3a A2-3', 'G3b-5']
RACE = {1: 'Mexican American', 2: 'Other Hispanic', 3: 'NH White', 4: 'NH Black', 6: 'NH Asian', 7: 'Other/multiple'}
PROFILE = ['age', 'egfr', 'acr', 'sbp', 'bun', 'uric_acid', 'glucose', 'bmi']


def wilson(k, n, z=1.96):
    if n == 0: return [np.nan, np.nan, np.nan]
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, c - h), min(1.0, c + h)]


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(thr[np.argmax(tpr - fpr)])


def annotate(d):
    e, a = d.egfr.values, d.acr.values
    d['G'] = np.select([e >= 90, e >= 60, e >= 45, e >= 30, e >= 15], ['G1', 'G2', 'G3a', 'G3b', 'G4'], 'G5')
    d['A'] = np.select([a < 30, a < 300], ['A1', 'A2'], 'A3')
    d['group'] = np.where(d.CKD == 0, 'no CKD', np.select(
        [(e >= 60) & (a < 300), e >= 60, (e >= 45) & (a < 30), e >= 45], GROUPS[:4], GROUPS[4]))
    G12, G3a, G3b = d.G.isin(['G1', 'G2']), d.G == 'G3a', d.G == 'G3b'
    d['risk'] = np.select([G12 & (d.A == 'A1'), (G12 & (d.A == 'A2')) | (G3a & (d.A == 'A1')),
                           (G12 & (d.A == 'A3')) | (G3a & (d.A == 'A2')) | (G3b & (d.A == 'A1'))],
                          ['low', 'moderate', 'high'], 'very high')
    # label close to a KDIGO cut-off (within a factor of 2 for ACR, within 10 units for eGFR)
    d['near_cut'] = np.where(d.CKD == 1, ((e >= 60) & (a < 60)) | ((e >= 50) & (e < 60) & (a < 30)),
                             (a >= 15) | ((e >= 60) & (e < 70)))
    d['age_band'] = pd.cut(d.age, [17, 39, 59, 200], labels=['18-39', '40-59', '60+']).astype(str)
    d['dm'] = np.where(d.diabetes == 1, 'diabetes', 'no diabetes')
    d['race_name'] = d.race.map(RACE)
    d['gaps'] = np.where(d.n_missing > 0, 'any input missing', 'complete')
    return d


def confusion(d, p, t):
    yh = (d[p] >= t).astype(int)
    return np.select([(d.CKD == 1) & (yh == 1), (d.CKD == 1) & (yh == 0), (d.CKD == 0) & (yh == 1)], ['TP', 'FN', 'FP'], 'TN')


def rate_table(d, col, by, outcome):
    """Miss rate (outcome FN among CKD) or false-positive rate (FP among non-CKD) by a grouping column."""
    rows = []
    sub = d[d.CKD == (1 if outcome == 'FN' else 0)]
    for g, s in sub.groupby(by, sort=False):
        k = int((s[col] == outcome).sum()); r = wilson(k, len(s))
        rows.append(dict(level=g, n=len(s), errors=k, rate=r[0], lo=r[1], hi=r[2]))
    return pd.DataFrame(rows)


def q(x):
    x = pd.Series(x).dropna(); return f'{x.median():.1f} ({x.quantile(.25):.1f}-{x.quantile(.75):.1f})'


def profile(d, col):
    rows = []
    for c in ['TP', 'FN', 'FP', 'TN']:
        s = d[d[col] == c]
        r = dict(cell=c, n=len(s), mean_risk=s.NephroFusion.mean(), female_pct=100 * s.sex_female.mean(),
                 diabetes_pct=100 * (s.diabetes == 1).mean(), gaps_pct=100 * (s.n_missing > 0).mean())
        for f in PROFILE: r[f] = q(s[f])
        rows.append(r)
    return pd.DataFrame(rows)


def smd(a, b):
    va, vb = np.nanvar(a), np.nanvar(b); s = np.sqrt((va + vb) / 2)
    return (np.nanmean(a) - np.nanmean(b)) / s if s > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default='results/ieee_revision/predictions.csv')
    ap.add_argument('--out', default='results/ieee_revision')
    ap.add_argument('--figdir', default='figures')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.figdir, exist_ok=True)
    D = annotate(pd.read_csv(a.pred))
    dev, ho = D[D.split == 'dev_oof'].copy(), D[D.split == 'holdout'].copy()
    feats = [c for c in D.columns if c in ['age', 'sex_female', 'income_ratio', 'bmi', 'waist', 'sbp', 'dbp', 'pulse', 'diabetes']] + \
        ['alt', 'albumin', 'alp', 'ast', 'bicarbonate', 'bun', 'chloride', 'ck', 'globulin', 'glucose', 'ggt', 'iron', 'ldh', 'osmolality',
         'phosphorus', 'potassium', 'sodium', 'bilirubin', 'calcium', 'cholesterol', 'total_protein', 'triglycerides', 'uric_acid']
    S = {}
    # thresholds from the development predictions
    thr = {m: youden(dev.CKD.values, dev[m].values) for m in CMP + ['Mean', 'RandomForest']}
    pos, neg = dev.loc[dev.CKD == 1, 'NephroFusion'], dev.loc[dev.CKD == 0, 'NephroFusion']
    t_lo, t_hi = float(np.quantile(pos, 0.10)), float(np.quantile(neg, 0.90))
    S['thresholds'] = dict(youden=thr, grey_low_sens90=t_lo, grey_high_spec90=t_hi)
    for nm, d in (('dev', dev), ('holdout', ho)):
        for m in CMP + ['Mean', 'RandomForest']:
            d[f'cell_{m}'] = confusion(d, m, thr[m])
        c = d['cell_NephroFusion']
        R = dict(n=len(d), ckd=int(d.CKD.sum()), auc={m: roc_auc_score(d.CKD, d[m]) for m in CMP + ['Mean', 'RandomForest']},
                 counts=c.value_counts().to_dict(), sens=float((c == 'TP').sum() / d.CKD.sum()), spec=float((c == 'TN').sum() / (1 - d.CKD).sum()))
        # composition of CKD cases and of misses
        ck = d[d.CKD == 1]
        R['ckd_groups'] = ck.group.value_counts().reindex(GROUPS).fillna(0).astype(int).to_dict()
        R['fn_groups'] = ck[ck.cell_NephroFusion == 'FN'].group.value_counts().reindex(GROUPS).fillna(0).astype(int).to_dict()
        R['albuminuria_only_share_of_ckd'] = float(((ck.egfr >= 60)).mean())
        R['albuminuria_only_share_of_fn'] = float((ck[ck.cell_NephroFusion == 'FN'].egfr >= 60).mean())
        # miss rate per CKD group and model
        mr = []
        for m in CMP + ['Mean', 'RandomForest']:
            t = rate_table(d, f'cell_{m}', 'group', 'FN'); t['model'] = m; mr.append(t)
            t = rate_table(d, f'cell_{m}', 'risk', 'FN'); t['model'] = m; mr.append(t)
        mr = pd.concat(mr); mr.to_csv(os.path.join(a.out, f'miss_rate_by_group_{nm}.csv'), index=False)
        R['miss_rate_nf'] = mr[mr.model == 'NephroFusion'].set_index('level')[['n', 'errors', 'rate', 'lo', 'hi']].to_dict('index')
        # label near the cut-off
        nc = []
        for out, lab in (('FN', 'CKD'), ('FP', 'no CKD')):
            t = rate_table(d, 'cell_NephroFusion', 'near_cut', out); t['class'] = lab; nc.append(t)
        R['near_cut'] = pd.concat(nc).to_dict('records')
        R['near_cut_share_of_errors'] = dict(
            FN=float(d[c == 'FN'].near_cut.mean()), FP=float(d[c == 'FP'].near_cut.mean()),
            CKD=float(d[d.CKD == 1].near_cut.mean()), noCKD=float(d[d.CKD == 0].near_cut.mean()))
        # false positives by eGFR band and ACR band
        nn = d[d.CKD == 0].copy()
        nn['egfr_band'] = pd.cut(nn.egfr, [0, 75, 90, 1e9], right=False, labels=['60-74', '75-89', '>=90']).astype(str)
        nn['acr_band'] = pd.cut(nn.acr, [0, 10, 15, 30], right=False, labels=['<10', '10-14', '15-29']).astype(str)
        fp = nn.groupby(['egfr_band', 'acr_band']).apply(lambda s: pd.Series(dict(n=len(s), fp=int((s.cell_NephroFusion == 'FP').sum())))).reset_index()
        fp['rate'] = fp.fp / fp.n; fp.to_csv(os.path.join(a.out, f'fp_by_kidney_band_{nm}.csv'), index=False)
        R['fp_by_band'] = fp.to_dict('records')
        # grey zone
        g = (d.NephroFusion >= t_lo) & (d.NephroFusion < t_hi)
        err = c.isin(['FN', 'FP'])
        R['grey'] = dict(share=float(g.mean()), prevalence=float(d.CKD[g].mean()), errors_in_zone=float(err[g].sum() / err.sum()),
                         error_rate_in_zone=float(err[g].mean()), error_rate_outside=float(err[~g].mean()),
                         npv_below=float(1 - d.CKD[d.NephroFusion < t_lo].mean()), share_below=float((d.NephroFusion < t_lo).mean()),
                         ppv_above=float(d.CKD[d.NephroFusion >= t_hi].mean()), share_above=float((d.NephroFusion >= t_hi).mean()),
                         fn_in_zone=float(g[c == 'FN'].mean()), fp_in_zone=float(g[c == 'FP'].mean()))
        # profiles and subgroups
        pr = profile(d, 'cell_NephroFusion'); pr.to_csv(os.path.join(a.out, f'profile_{nm}.csv'), index=False)
        R['profile'] = pr.to_dict('records')
        sg = []
        for by in ('age_band', 'sex_female', 'dm', 'race_name', 'gaps'):
            for out in ('FN', 'FP'):
                t = rate_table(d, 'cell_NephroFusion', by, out); t['by'] = by; t['type'] = out; sg.append(t)
        sg = pd.concat(sg); sg.to_csv(os.path.join(a.out, f'subgroup_errors_{nm}.csv'), index=False)
        R['subgroups'] = sg.to_dict('records')
        # what separates misses from detected cases, and false alarms from true negatives
        R['smd_FN_vs_TP'] = dict(sorted({f: smd(d.loc[c == 'FN', f], d.loc[c == 'TP', f]) for f in feats}.items(), key=lambda kv: -abs(kv[1]))[:10])
        R['smd_FP_vs_TN'] = dict(sorted({f: smd(d.loc[c == 'FP', f], d.loc[c == 'TN', f]) for f in feats}.items(), key=lambda kv: -abs(kv[1]))[:10])
        # do other model families miss the same patients?
        fnN, fpN = c == 'FN', c == 'FP'
        ov = {}
        for m in CMP[1:] + ['Mean', 'RandomForest']:
            ov[m] = dict(fn_shared=float((d[f'cell_{m}'][fnN] == 'FN').mean()), fp_shared=float((d[f'cell_{m}'][fpN] == 'FP').mean()))
        allfn = np.logical_and.reduce([d[f'cell_{m}'] == 'FN' for m in CMP]); allfp = np.logical_and.reduce([d[f'cell_{m}'] == 'FP' for m in CMP])
        anyfn = np.logical_or.reduce([d[f'cell_{m}'] == 'FN' for m in CMP])
        ov['missed_by_all_five'] = dict(n=int(allfn.sum()), share_of_nf_fn=float(allfn.sum() / fnN.sum()), share_of_ckd=float(allfn.sum() / d.CKD.sum()),
                                        albuminuria_only=float((d.egfr[allfn] >= 60).mean()), any_model_fn=int(anyfn.sum()))
        ov['false_alarm_by_all_five'] = dict(n=int(allfp.sum()), share_of_nf_fp=float(allfp.sum() / fpN.sum()))
        R['overlap'] = ov
        # error taxonomy (rule based, first matching rule wins)
        dm = d.diabetes == 1; htn = d.sbp >= 130; old = d.age >= 60
        fnr = np.select([fnN & (d.egfr >= 60) & ~dm & ~htn, fnN & (d.egfr >= 60), fnN & (d.egfr >= 45) & (d.acr < 30), fnN],
                        ['F1 albuminuria, no diabetes or raised BP', 'F2 albuminuria with diabetes or raised BP', 'F3 mild eGFR loss only', 'F4 other'], '')
        fpr_ = np.select([fpN & ((d.egfr < 75) | (d.acr >= 15)), fpN & (old | dm | htn), fpN],
                         ['P1 kidney values near the cut-off', 'P2 older age, diabetes or raised BP, normal kidney values', 'P3 other'], '')
        R['taxonomy_FN'] = pd.Series(fnr[fnN]).value_counts().to_dict(); R['taxonomy_FP'] = pd.Series(fpr_[fpN]).value_counts().to_dict()
        d['fn_type'], d['fp_type'] = fnr, fpr_
        tx = []
        for col in ('fn_type', 'fp_type'):
            for k, s in d[d[col] != ''].groupby(col):
                tx.append(dict(type=k, n=len(s), age=q(s.age), egfr=q(s.egfr), acr=q(s.acr), sbp=q(s.sbp), diabetes_pct=100 * (s.diabetes == 1).mean(),
                               risk=q(s.NephroFusion), female_pct=100 * s.sex_female.mean(),
                               shared_all=float(np.mean(np.logical_and.reduce([s[f'cell_{m}'] == ('FN' if col == 'fn_type' else 'FP') for m in CMP])))))
        pd.DataFrame(tx).to_csv(os.path.join(a.out, f'taxonomy_{nm}.csv'), index=False)
        R['taxonomy_detail'] = tx
        S[nm] = R
        d.to_csv(os.path.join(a.out, f'cells_{nm}.csv'), index=False)
        if nm == 'dev': dev = d
        else: ho = d
    json.dump(S, open(os.path.join(a.out, 'failure_summary.json'), 'w'), indent=1, default=float)
    print(json.dumps(S, indent=1, default=lambda x: round(float(x), 4)))
    make_figure(dev, ho, S, a.figdir)


def make_figure(dev, ho, S, figdir):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 10.5, 'axes.labelsize': 10, 'xtick.labelsize': 9,
                         'ytick.labelsize': 9, 'legend.fontsize': 8.5, 'legend.frameon': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                         'axes.axisbelow': True, 'pdf.fonttype': 42, 'savefig.dpi': 400})
    col = {'NephroFusion': '#257de0', 'XGBoost': '#f47230', 'RenalFormer': '#b0329e', 'LogReg': '#555555'}
    fig, ax = plt.subplots(1, 4, figsize=(11.2, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1.0, 1.15, 1.15]))
    # (a) miss rate by CKD category (development predictions)
    mods = ['NephroFusion', 'XGBoost', 'RenalFormer', 'LogReg']; x = np.arange(len(GROUPS)); w = 0.2
    for i, m in enumerate(mods):
        t = rate_table(dev, f'cell_{m}', 'group', 'FN').set_index('level').reindex(GROUPS)
        ax[0].bar(x + (i - 1.5) * w, 100 * t.rate, w, color=col[m], label=LABEL[m],
                  yerr=[100 * (t.rate - t.lo), 100 * (t.hi - t.rate)] if m == 'NephroFusion' else None, error_kw=dict(lw=0.7, capsize=1.5))
    n = dev[dev.CKD == 1].group.value_counts().reindex(GROUPS)
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{(g if ' ' in g else g + ' A1-3').replace(' ', chr(10)).replace('-', '–')}\nn={k}" for g, k in zip(GROUPS, n)], fontsize=8.5)
    ax[0].set_ylabel('Missed CKD cases (%)'); ax[0].set_title('Misses by KDIGO category'); ax[0].legend(loc='upper right', ncol=1, fontsize=8)
    # (b) false positives among adults without CKD, by eGFR and ACR band
    fp = pd.DataFrame(S['dev']['fp_by_band'])
    eg, ac = ['>=90', '75-89', '60-74'], ['<10', '10-14', '15-29']
    M = fp.pivot(index='egfr_band', columns='acr_band', values='rate').reindex(index=eg, columns=ac)
    N = fp.pivot(index='egfr_band', columns='acr_band', values='n').reindex(index=eg, columns=ac)
    ax[1].grid(False); im = ax[1].imshow(100 * M.values, cmap='Oranges', vmin=0, vmax=max(60, 100 * np.nanmax(M.values)), aspect='auto')
    for i in range(3):
        for j in range(3):
            v = 100 * M.values[i, j]
            ax[1].text(j, i, f'{v:.0f}%\nn={int(N.values[i, j])}', ha='center', va='center', fontsize=8.5, color='white' if v > 40 else '#191919')
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(ac); ax[1].set_yticks(range(3)); ax[1].set_yticklabels(['≥90', '75–89', '60–74'])
    ax[1].set_xlabel('ACR (mg/g)'); ax[1].set_ylabel('eGFR (mL/min/1.73 m²)'); ax[1].set_title('False alarms, no CKD')
    for s in ax[1].spines.values(): s.set_visible(False)
    # (c) predicted risk by class with the grey zone
    th = S['thresholds']; bins = np.linspace(0, 1, 41)
    ax[2].axvspan(th['grey_low_sens90'], th['grey_high_spec90'], color='#bbbbbb', alpha=0.35, lw=0, label='Grey zone')
    ax[2].hist(dev.loc[dev.CKD == 0, 'NephroFusion'], bins, density=True, color='#7fb4ee', alpha=0.8, label='No CKD')
    ax[2].hist(dev.loc[dev.CKD == 1, 'NephroFusion'], bins, density=True, histtype='step', color='#c0392b', lw=1.3, label='CKD')
    ax[2].axvline(th['youden']['NephroFusion'], color='#191919', ls='--', lw=0.9, label='Youden threshold')
    ax[2].set_xlim(0, 0.9); ax[2].set_xlabel('NephroFusion risk'); ax[2].set_ylabel('Density'); ax[2].set_title('Risk and grey zone')
    g = S['dev']['grey']
    ax[2].text(0.97, 0.55, f"zone: {100 * g['share']:.0f}% of adults\n{100 * g['errors_in_zone']:.0f}% of errors", transform=ax[2].transAxes,
               ha='right', va='top', fontsize=8.5)
    ax[2].legend(loc='upper right', fontsize=8)
    # (d) misses and false alarms by age band and diabetes, development and hold-out
    lv = [('age_band', '18-39', '18–39'), ('age_band', '40-59', '40–59'), ('age_band', '60+', '60+'), ('dm', 'no diabetes', 'No DM'), ('dm', 'diabetes', 'DM')]
    x = np.arange(len(lv)); w = 0.2
    for k, (nm, d, alpha) in enumerate((('dev', dev, 1.0), ('holdout', ho, 0.55))):
        fn = rate_table(d, 'cell_NephroFusion', 'age_band', 'FN').set_index('level').rate.to_dict() | rate_table(d, 'cell_NephroFusion', 'dm', 'FN').set_index('level').rate.to_dict()
        fp = rate_table(d, 'cell_NephroFusion', 'age_band', 'FP').set_index('level').rate.to_dict() | rate_table(d, 'cell_NephroFusion', 'dm', 'FP').set_index('level').rate.to_dict()
        ax[3].bar(x - 1.5 * w + k * w, [100 * fn[l] for _, l, _ in lv], w, color='#c0392b', alpha=alpha, label=f'Missed CKD, {"CV" if nm == "dev" else "hold-out"}')
        ax[3].bar(x + 0.5 * w + k * w, [100 * fp[l] for _, l, _ in lv], w, color='#257de0', alpha=alpha, label=f'False alarm, {"CV" if nm == "dev" else "hold-out"}')
    ax[3].set_xticks(x); ax[3].set_xticklabels(['18–\n39', '40–\n59', '60+', 'No\nDM', 'DM'], fontsize=8.5); ax[3].set_ylabel('Rate (%)'); ax[3].set_title('Errors by age and diabetes')
    ax[3].set_ylim(0, 125); ax[3].set_yticks([0, 20, 40, 60, 80, 100])
    ax[3].legend(loc='upper center', fontsize=7.6, ncol=2, columnspacing=0.8, handlelength=1.2)
    for i, letter in enumerate('abcd'):
        ax[i].text(-0.2 if i != 1 else -0.33, 1.06, f'({letter})', transform=ax[i].transAxes, fontsize=11.5, fontweight='bold', va='bottom')
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(figdir, 'figure3_failure_analysis.png'), dpi=400, facecolor='white'); fig.savefig(os.path.join(figdir, 'figure3_failure_analysis.pdf'), facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
