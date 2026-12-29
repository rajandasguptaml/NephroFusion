"""Data-section checks of the IEEE NephroFusion paper (Sections III and VI-B): cohort counts, how well the pattern of
missing values alone predicts the label, and the TreeSHAP ranking of the inputs.

  * counts: adults, CKD cases, low eGFR, high ACR, both, share of empty cells (per class on UCI);
  * missing-pattern AUC: logistic regression on the missing-value indicators only, 5 x 5 stratified cross-validation;
  * TreeSHAP: the XGBoost expert fitted on the whole cohort, mean absolute SHAP value per input.

    python scripts/14_ieee_data_checks.py

Output: results/ieee_main/data_checks.json and results/ieee_main/shap_importance.csv. Runs in under a minute.
"""
import argparse, importlib.util, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('NTHREADS', '1')
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from nephrofusion.core import make_tree

spec = importlib.util.spec_from_file_location('p13', os.path.join(os.path.dirname(__file__), '13_ieee_main_results.py'))
p13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p13)


def missing_pattern_auc(X, y, reps=5):
    M = np.isnan(X).astype(float); fold, pooled = [], []
    for r in range(reps):
        cv = StratifiedKFold(5, shuffle=True, random_state=r)
        p = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000), M, y, cv=cv, method='predict_proba')[:, 1]
        pooled.append(roc_auc_score(y, p)); fold += [roc_auc_score(y[b], p[b]) for _, b in cv.split(M, y)]
    return dict(fold_mean=float(np.mean(fold)), fold_sd=float(np.std(fold, ddof=1)), pooled_mean=float(np.mean(pooled)))


def shap_rank(X, y, names):
    booster = make_tree('XGBoost', 0).fit(X, y).get_booster()
    c = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]          # last column is the bias term
    return pd.DataFrame({'feature': names, 'mean_abs_shap': np.abs(c).mean(0)}).sort_values('mean_abs_shap', ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nhanes', default='data/nhanes_2021_2023.csv')
    ap.add_argument('--uci', default='data/uci_ckd_clean.csv')
    ap.add_argument('--out', default='results/ieee_main')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    Xn, yn, fn = p13.load_nhanes(a.nhanes); Xu, yu, fu = p13.load_uci(a.uci)
    d = pd.read_csv(a.nhanes); d = d[d.cycle == 'L']
    out = {'nhanes': dict(adults=int(len(yn)), inputs=len(fn), ckd=int(yn.sum()), prevalence=float(yn.mean()),
                          low_egfr=int((d.egfr < 60).sum()), high_acr=int((d.acr >= 30).sum()),
                          both=int(((d.egfr < 60) & (d.acr >= 30)).sum()), empty_cells=float(np.isnan(Xn).mean()),
                          missing_pattern_auc=missing_pattern_auc(Xn, yn)),
           'uci': dict(patients=int(len(yu)), inputs=len(fu), ckd=int(yu.sum()), empty_cells=float(np.isnan(Xu).mean()),
                       empty_cells_ckd=float(np.isnan(Xu[yu == 1]).mean()), empty_cells_not_ckd=float(np.isnan(Xu[yu == 0]).mean()),
                       missing_pattern_auc=missing_pattern_auc(Xu, yu))}
    tabs = []
    for ds, X, y, f in (('nhanes', Xn, yn, fn), ('uci', Xu, yu, fu)):
        t = shap_rank(X, y, f); t.insert(0, 'cohort', ds); tabs.append(t)
        out[ds]['shap_top5'] = t.feature.head(5).tolist()
    pd.concat(tabs).to_csv(os.path.join(a.out, 'shap_importance.csv'), index=False)
    json.dump(out, open(os.path.join(a.out, 'data_checks.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
