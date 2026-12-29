"""Main results of the IEEE NephroFusion paper: Table 1 (cross-validation), Table 2 (hold-out), the ablation and the
missing-value robustness curves (Figure 2), and the gate weights, on NHANES 2021-2023 and on the UCI cohort.

Protocol (same splits and seeds as scripts/10_ieee_predictions.py):
  NHANES cycle L, 5,516 adults, 32 inputs; stratified 20% hold-out (random_state 2026) used once;
  2 x 5 stratified cross-validation on the 4,412 development adults (random_state = repeat).
  UCI, 400 patients, 24 inputs; 3 x 5 stratified cross-validation (random_state = repeat).
  NephroFusion: six experts, gate on the scaled inputs trained on inner five-fold out-of-fold logits, temperature.
  Stacking (trees): logistic regression on the inner out-of-fold logits of the four tree experts.
  Robustness: an extra 10-40% of the observed test cells is hidden completely at random (any input, including age
  and sex); one draw per cross-validation fold, five draws on the hold-out set.

    NTHREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/13_ieee_main_results.py --jobs 10
    python scripts/13_ieee_main_results.py --analyze

The first command writes results/ieee_main/raw.pkl (all predictions), the tables, and Figure 2 of the paper
(figures/figure2_ablation_robustness.png); each finished split is saved under results/ieee_main/jobs/, so an
interrupted run resumes where it stopped. The second command rebuilds the tables and the figure from raw.pkl; --figure redraws the figure only.
"""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('NTHREADS', '1')
import numpy as np, pandas as pd
from scipy import stats as st
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from nephrofusion.core import (Fitted, EXPERTS, CLASSIC, fit_gate, gate_apply, fit_temperature, sigmoid,
                               metrics, ece_score)

DROP = ['CKD', 'cycle', 'race', 'weight', 'egfr', 'scr', 'acr', 'SEQN']
HOLDOUT_SEED, N_REP_NH, N_REP_UCI = 2026, 2, 3
BASE = CLASSIC + ['RandomForest', 'ExtraTrees', 'XGBoost', 'LightGBM', 'CatBoost',
                  'MLP', 'TabNet', 'FT-Transformer', 'TabM-mini', 'RenalFormer']
TREE_IX, NEURAL_IX = [0, 1, 2, 3], [4, 5]          # positions in EXPERTS
LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4]
UCI_MAP = {'normal': 0, 'abnormal': 1, 'notpresent': 0, 'present': 1, 'no': 0, 'yes': 1, 'good': 0, 'poor': 1}


# ------------------------------------------------------------------ data
def load_nhanes(path):
    d = pd.read_csv(path); d = d[d.cycle == 'L'].reset_index(drop=True)
    feats = [c for c in d.columns if c not in DROP]
    return d[feats].values.astype(float), d.CKD.values.astype(int), feats


def load_uci(path):
    u = pd.read_csv(path)
    y = u.pop('class').values.astype(int)
    for c in u.columns:
        if u[c].dtype == object:
            u[c] = u[c].str.strip().map(UCI_MAP)
    return u.values.astype(float), y, list(u.columns)


# ------------------------------------------------------------------ fitting
def gated(Z, Xs, y, cols, seed, kl=0.05, temperature=True):
    g = fit_gate(Z[:, cols], Xs, y, seed, kl=kl)
    T = fit_temperature(gate_apply(g, Z[:, cols], Xs)[0], y) if temperature else 1.0
    return cols, g, T


def fit_job(X, y, ds, seed):
    """All base models on the training set, plus the fusion heads fitted on inner out-of-fold expert logits."""
    Z = np.zeros((len(y), len(EXPERTS)))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        f = Fitted().fit(X[a], y[a], ds, seed, EXPERTS)
        for j, nm in enumerate(EXPERTS):
            Z[b, j] = f.logit(X[b], nm)
    full = Fitted().fit(X, y, ds, seed, BASE)
    Xs = full.prep.transform(X)[0]
    allc = list(range(len(EXPERTS)))
    heads = {'NephroFusion': gated(Z, Xs, y, allc, seed),
             'w/o temperature scaling': gated(Z, Xs, y, allc, seed, temperature=False),
             'gate, lambda 0': gated(Z, Xs, y, allc, seed, kl=0.0),
             'Trees only (gated)': gated(Z, Xs, y, TREE_IX, seed),
             'Neural only (gated)': gated(Z, Xs, y, NEURAL_IX, seed)}
    for j, nm in enumerate(EXPERTS):
        heads[f'w/o {nm}'] = gated(Z, Xs, y, [c for c in allc if c != j], seed)
    lin = {'Linear stacking (no gate)': (allc, LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)),
           'Stacking (trees)': (TREE_IX, LogisticRegression(C=1.0, max_iter=2000).fit(Z[:, TREE_IX], y))}
    return full, heads, lin


def predict_all(model, X):
    full, heads, lin = model
    out = {nm: full.predict(X, nm) for nm in BASE}
    Z = np.stack([full.logit(X, nm) for nm in EXPERTS], 1)
    Xs = full.prep.transform(X)[0]
    w = None
    for nm, (cols, g, T) in heads.items():
        z, ww = gate_apply(g, Z[:, cols], Xs); out[nm] = sigmoid(z / T)
        if nm == 'NephroFusion': w = ww
    for nm, (cols, lr) in lin.items():
        out[nm] = lr.predict_proba(Z[:, cols])[:, 1]
    out['Mean of experts (no gate)'] = sigmoid(Z.mean(1))
    return out, w, heads['NephroFusion'][2]


def hide(X, level, rng):
    if level == 0: return X
    Xc = X.copy(); m = (rng.random(X.shape) < level) & ~np.isnan(X)
    Xc[m] = np.nan; return Xc


def run_job(idx, out, tag, X, y, tr, te, ds, seed, draws):
    """One train/test split. The result is saved as soon as it is done, so an interrupted run resumes where it stopped."""
    ck = os.path.join(out, 'jobs', f'job_{idx:02d}.pkl')
    if os.path.exists(ck):
        return pickle.load(open(ck, 'rb'))
    model = fit_job(X[tr], y[tr], ds, seed)
    res = {'tag': tag, 'te': te, 'y': y[te], 'pred': {}}
    for lv in LEVELS:
        res['pred'][lv] = []
        for d in range(draws if lv > 0 else 1):
            rng = np.random.default_rng([idx, d, int(lv * 100)])
            p, w, T = predict_all(model, hide(X[te], lv, rng))
            res['pred'][lv].append(p)
            if lv == 0: res['gate_w'], res['T'] = w, T
    pickle.dump(res, open(ck + '.tmp', 'wb')); os.replace(ck + '.tmp', ck)
    return res


# ------------------------------------------------------------------ analysis helpers
def corrected_t(a, b, n_tr, n_te):
    """Corrected resampled t-test (Nadeau and Bengio) on paired fold scores."""
    d = np.asarray(a) - np.asarray(b); J = len(d)
    v = (1 / J + n_te / n_tr) * d.var(ddof=1)
    if v == 0: return float(d.mean()), 1.0, (d.mean(), d.mean())
    t = d.mean() / np.sqrt(v); p = 2 * st.t.sf(abs(t), J - 1)
    h = st.t.ppf(0.975, J - 1) * np.sqrt(v)
    return float(d.mean()), float(p), (float(d.mean() - h), float(d.mean() + h))


def cv_tables(R, names, n_tr, n_te, ref='NephroFusion'):
    fold_auc = {nm: [roc_auc_score(r['y'], r['pred'][0.0][0][nm]) for r in R] for nm in names}
    y = np.concatenate([r['y'] for r in R])
    rows = []
    for nm in names:
        p = np.concatenate([r['pred'][0.0][0][nm] for r in R])
        m = metrics(y, p)
        diff, pv, _ = corrected_t(fold_auc[ref], fold_auc[nm], n_tr, n_te) if nm != ref else (0, np.nan, None)
        rows.append(dict(model=nm, auc=np.mean(fold_auc[nm]), sd=np.std(fold_auc[nm], ddof=1), ap=m['ap'],
                         sens=m['sens'], spec=m['spec'], mcc=m['mcc'], acc=m['acc'], brier=m['brier'], ece=m['ece'],
                         p_vs_nephrofusion=pv))
    rob = []
    for nm in names:
        for lv in LEVELS:
            a = [np.mean([roc_auc_score(r['y'], q[nm]) for q in r['pred'][lv]]) for r in R]
            rob.append(dict(model=nm, level=lv, auc=np.mean(a), sd=np.std(a, ddof=1)))
    return pd.DataFrame(rows), pd.DataFrame(rob), fold_auc


def analyze(out):
    from nephrofusion.stats import boot_auc, diff_ci
    raw = pickle.load(open(os.path.join(out, 'raw.pkl'), 'rb'))
    names = BASE + ['Stacking (trees)', 'NephroFusion', 'Mean of experts (no gate)', 'Linear stacking (no gate)',
                    'w/o temperature scaling', 'gate, lambda 0', 'Trees only (gated)', 'Neural only (gated)'] + \
            [f'w/o {e}' for e in EXPERTS]
    summary = {}
    for ds, n_tr, n_te in (('nhanes', 4412 * 0.8, 4412 * 0.2), ('uci', 320, 80)):
        R = [r for r in raw if r['tag'].startswith(f'{ds}_cv')]
        cv, rob, fa = cv_tables(R, names, n_tr, n_te)
        cv.to_csv(os.path.join(out, f'table1_{ds}_cv.csv'), index=False)
        rob.to_csv(os.path.join(out, f'robustness_{ds}_cv.csv'), index=False)
        abl = []
        for nm in names[len(BASE) + 2:]:
            d, p, ci = corrected_t(fa[nm], fa['NephroFusion'], n_tr, n_te)
            abl.append(dict(variant=nm, delta_auc=d, lo=ci[0], hi=ci[1], p=p))
        pd.DataFrame(abl).to_csv(os.path.join(out, f'ablation_{ds}_cv.csv'), index=False)
        W = np.concatenate([r['gate_w'] for r in R])
        summary[ds] = dict(gate_mean_weights=dict(zip(EXPERTS, W.mean(0).round(4).tolist())),
                           gate_patient_sd_max_within_fold=float(max(r['gate_w'].std(0).max() for r in R)),
                           temperature=float(np.mean([r['T'] for r in R])))
    # hold-out
    h = [r for r in raw if r['tag'] == 'nhanes_holdout'][0]; y = h['y']
    clean = h['pred'][0.0][0]
    ci, boots = boot_auc(y, {k: clean[k] for k in names}, B=1000, seed=0)
    rows = []
    for nm in names:
        rows.append(dict(model=nm, auc=ci[nm][0], lo=ci[nm][1], hi=ci[nm][2], brier=float(np.mean((clean[nm] - y) ** 2)),
                         ece=ece_score(y, clean[nm]),
                         **{f'auc_{int(lv*100)}': float(np.mean([roc_auc_score(y, q[nm]) for q in h['pred'][lv]]))
                            for lv in LEVELS[1:]}))
    pd.DataFrame(rows).to_csv(os.path.join(out, 'table2_nhanes_holdout.csv'), index=False)
    d = diff_ci(boots['NephroFusion'], boots['XGBoost'], ci['NephroFusion'][0] - ci['XGBoost'][0])
    summary['holdout_nephrofusion_minus_xgboost'] = [float(x) for x in d[:3]]
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------ Figure 2 of the paper
def spread(ys, gap):
    """Move label positions apart until neighbours are at least `gap` apart; the order is kept."""
    ys = np.array(ys, float); o = np.argsort(ys)
    for lo, hi in zip(o[:-1], o[1:]):
        if ys[hi] - ys[lo] < gap: ys[hi] = ys[lo] + gap
    return ys


def make_figure(out, figdir='figures'):
    """Figure 2 of the paper (ablation and robustness) from the tables written by analyze(). Drawn at print size
    (7.16 in wide) and saved as <figdir>/figure2_ablation_robustness.png and .pdf."""
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'legend.frameon': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                         'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'axes.axisbelow': True, 'pdf.fonttype': 42, 'savefig.dpi': 500})
    ink, ctx = '#222222', '#8a8a8a'
    # colour, line style, marker, width; the four colours were checked with a colour-vision-deficiency validator (all pairs)
    sty = {'NephroFusion': ('#257de0', '-', 'o', 1.9), 'RenalFormer': ('#b0329e', '-', 's', 1.1),
           'XGBoost': ('#f47230', '--', 'v', 1.1), 'CatBoost': ('#12a594', ':', 'D', 1.2)}
    abl = pd.read_csv(os.path.join(out, 'ablation_nhanes_cv.csv')).set_index('variant')
    rob = {ds: pd.read_csv(os.path.join(out, f'robustness_{ds}_cv.csv')) for ds in ('nhanes', 'uci')}
    ho = pd.read_csv(os.path.join(out, 'table2_nhanes_holdout.csv')).set_index('model')
    x = [int(100 * lv) for lv in LEVELS]
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.5), gridspec_kw=dict(width_ratios=[0.95, 1.0, 1.0, 1.42]))

    def end_labels(a, items, gap=0.075):
        """Names at the right end of the lines, in text ink; a thin leader joins a moved label to its line."""
        lo, hi = a.get_ylim(); ys = spread([v for _, v in items], gap * (hi - lo))
        for (txt, v), yy in zip(items, ys):
            a.annotate(txt, (x[-1], v), xytext=(x[-1] + 4.5, yy), textcoords='data', va='center', fontsize=6.5, color=ink,
                       bbox=dict(fc='white', ec='none', pad=0.5),
                       arrowprops=dict(arrowstyle='-', color='#b0b0b0', lw=0.5, shrinkA=0, shrinkB=2) if abs(yy - v) > 1e-9 else None)

    rows = [('w/o temperature scaling', 'No temperature'), ('Mean of experts (no gate)', 'Mean, no gate'),
            ('Linear stacking (no gate)', 'Linear stack'), ('Trees only (gated)', 'Trees only'), ('Neural only (gated)', 'Neural only'),
            ('w/o RenalFormer', 'No RenalFormer'), ('w/o TabM-mini', 'No TabM-mini'), ('w/o RandomForest', 'No Random Forest')]
    yy = np.arange(len(rows))[::-1]; d = abl.loc[[r for r, _ in rows]]
    ax[0].axvline(0, color=ink, lw=0.7)
    ax[0].errorbar(1000 * d.delta_auc, yy, xerr=[1000 * (d.delta_auc - d.lo), 1000 * (d.hi - d.delta_auc)], fmt='o', color='#444444',
                   ms=3.2, lw=0.9, capsize=1.8, capthick=0.9)
    ax[0].set_yticks(yy); ax[0].set_yticklabels([l for _, l in rows]); ax[0].grid(axis='y', visible=False)
    ax[0].set_ylim(-0.6, len(rows) - 0.4)
    ax[0].set_xlabel('Change in AUC (\u00d710$^{-3}$)'); ax[0].set_title('Ablation, NHANES CV')

    def curves(a, t, title):
        ends = []
        for nm, short, ls in (('RandomForest', 'RF', (0, (5, 2))), ('LogReg', 'LR', (0, (1, 1.5)))):   # context lines
            v = t[t.model == nm].set_index('level').auc.reindex(LEVELS).values
            a.plot(x, v, color=ctx, ls=ls, lw=0.9, marker='o', ms=2, zorder=2); ends.append((short, v[-1]))
        for nm, (c, ls, mk, lw) in sty.items():
            v = t[t.model == nm].set_index('level').auc.reindex(LEVELS).values
            a.plot(x, v, color=c, ls=ls, lw=lw, marker=mk, ms=3.6, mec='white', mew=0.5, zorder=4 if nm == 'NephroFusion' else 3, label=nm)
        a.set_xticks(x); a.set_xlim(-2, 50); a.set_xlabel('Extra missing values (%)'); a.set_title(title)
        end_labels(a, ends)
    curves(ax[1], rob['uci'], 'UCI, CV'); ax[1].set_ylabel('AUC')
    curves(ax[2], rob['nhanes'], 'NHANES, CV')

    cols = ['auc'] + [f'auc_{k}' for k in x[1:]]
    var = [('XGBoost', 'XGBoost', sty['XGBoost'][0], '--', 'v', 1.1), ('Trees only (gated)', 'Trees only', '#555555', (0, (5, 2)), '^', 1.0),
           ('Neural only (gated)', 'Neural only', '#555555', (0, (1, 1.5)), 's', 1.0), ('NephroFusion', 'NephroFusion', sty['NephroFusion'][0], '-', 'o', 1.9)]
    ends = []
    for nm, lb, c, ls, mk, lw in var:
        v = ho.loc[nm, cols].values.astype(float)
        ax[3].plot(x, v, color=c, ls=ls, lw=lw, marker=mk, ms=3.6, mec='white', mew=0.5, zorder=3); ends.append((lb, v[-1]))
    v = ho.loc['Mean of experts (no gate)', cols].values.astype(float)        # open diamonds, so the line under them stays visible
    ax[3].plot(x, v, ls='none', marker='D', ms=5.2, mfc='none', mec=ink, mew=0.8, zorder=5)
    ax[3].set_xticks(x); ax[3].set_xlim(-2, 76); ax[3].set_xlabel('Extra missing values (%)', x=0.28); ax[3].set_title('NHANES hold-out', x=0.4)
    ax[3].spines['bottom'].set_bounds(-2, 42)
    end_labels(ax[3], ends)
    ax[3].legend([Line2D([], [], ls='none', marker='D', ms=5.2, mfc='none', mec=ink, mew=0.8)], ['Mean, no gate'], loc='upper right',
                 handletextpad=0.2, borderaxespad=0.1)
    for i, a in enumerate(ax):
        a.set_title(f'({"abcd"[i]})', loc='left', fontweight='bold', x=(-0.9, -0.22, -0.22, -0.16)[i])
    h, l = ax[2].get_legend_handles_labels()
    h += [Line2D([], [], color=ctx, ls=(0, (5, 2)), lw=0.9, marker='o', ms=2), Line2D([], [], color=ctx, ls=(0, (1, 1.5)), lw=0.9, marker='o', ms=2)]
    l += ['Random Forest (RF)', 'Logistic regression (LR)']
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=0.6)
    fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.0), handlelength=2.6, columnspacing=1.3, borderaxespad=0.1)
    os.makedirs(figdir, exist_ok=True); path = os.path.join(figdir, 'figure2_ablation_robustness')
    fig.savefig(path + '.png', bbox_inches='tight', pad_inches=0.03); fig.savefig(path + '.pdf', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig); print('figure written:', path + '.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nhanes', default='data/nhanes_2021_2023.csv')
    ap.add_argument('--uci', default='data/uci_ckd_clean.csv')
    ap.add_argument('--out', default='results/ieee_main')
    ap.add_argument('--figdir', default='figures', help='folder for Figure 2')
    ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--analyze', action='store_true', help='rebuild the tables and the figure from raw.pkl')
    ap.add_argument('--figure', action='store_true', help='redraw the figure from the tables')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.figure:
        return make_figure(a.out, a.figdir)
    if a.analyze:
        analyze(a.out); return make_figure(a.out, a.figdir)
    from joblib import Parallel, delayed
    Xn, yn, fn = load_nhanes(a.nhanes); Xu, yu, fu = load_uci(a.uci)
    dev, hold = train_test_split(np.arange(len(yn)), test_size=0.2, stratify=yn, random_state=HOLDOUT_SEED)
    jobs = []
    for r in range(N_REP_NH):
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=r).split(Xn[dev], yn[dev]):
            jobs.append((f'nhanes_cv{r}', Xn, yn, dev[a_], dev[b_], 'nhanes', r, 1))
    jobs.append(('nhanes_holdout', Xn, yn, dev, hold, 'nhanes', 0, 5))
    for r in range(N_REP_UCI):
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=r).split(Xu, yu):
            jobs.append((f'uci_cv{r}', Xu, yu, a_, b_, 'uci', r, 1))
    print(f'NHANES {len(yn)} x {len(fn)}, UCI {len(yu)} x {len(fu)}; {len(jobs)} jobs', flush=True)
    os.makedirs(os.path.join(a.out, 'jobs'), exist_ok=True)
    raw = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_job)(i, a.out, *j) for i, j in enumerate(jobs))
    pickle.dump(raw, open(os.path.join(a.out, 'raw.pkl'), 'wb'))
    analyze(a.out); make_figure(a.out, a.figdir)


if __name__ == '__main__':
    main()
