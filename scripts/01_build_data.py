"""Build the NHANES analysis table used in the paper (cycle L, August 2021 to August 2023).

NHANES files are public CDC/NCHS data. Download the XPT files DEMO_L, BIOPRO_L, ALB_CR_L, BMX_L, BPXO_L and DIQ_L,
place them in <raw>/L/ and run

    python scripts/01_build_data.py --raw raw --out data

This writes data/nhanes_2021_2023.csv (adults with serum creatinine and urine albumin-to-creatinine ratio, pregnant
women removed) and data/nhanes_summary.json. The label is CKD-EPI 2021 eGFR below 60 or ACR of at least 30 mg/g.
eGFR, serum creatinine and ACR are kept as audit columns and are never model inputs. CSV copies of the XPT files
are also accepted. Other cycles (H, I, P) can be built with --cycles; the paper does not use them.
"""
import argparse, json, os
import numpy as np, pandas as pd

CYCLES = {'H': ('2013-2014', '_H'), 'I': ('2015-2016', '_I'), 'P': ('2017-Mar 2020', 'P_'), 'L': ('2021-2023', '_L')}
LABS = {'LBXSATSI': 'alt', 'LBXSAL': 'albumin', 'LBXSAPSI': 'alp', 'LBXSASSI': 'ast', 'LBXSC3SI': 'bicarbonate', 'LBXSBU': 'bun',
        'LBXSCLSI': 'chloride', 'LBXSCK': 'ck', 'LBXSGB': 'globulin', 'LBXSGL': 'glucose', 'LBXSGTSI': 'ggt', 'LBXSIR': 'iron',
        'LBXSLDSI': 'ldh', 'LBXSOSSI': 'osmolality', 'LBXSPH': 'phosphorus', 'LBXSKSI': 'potassium', 'LBXSNASI': 'sodium',
        'LBXSTB': 'bilirubin', 'LBXSCA': 'calcium', 'LBXSCH': 'cholesterol', 'LBXSTP': 'total_protein', 'LBXSTR': 'triglycerides',
        'LBXSUA': 'uric_acid'}
BASE = {'RIDAGEYR': 'age', 'INDFMPIR': 'income_ratio', 'BMXBMI': 'bmi', 'BMXWAIST': 'waist'}
NONLAB = ['age', 'sex_female', 'income_ratio', 'bmi', 'waist', 'sbp', 'dbp', 'pulse', 'diabetes']
FEATURES = NONLAB + list(LABS.values())


def read(raw, cyc, module):
    suf = CYCLES[cyc][1]
    name = (suf + module) if suf == 'P_' else (module + suf)
    for ext, fn in (('.xpt', lambda p: pd.read_sas(p, format='xport', encoding='utf-8')), ('.XPT', lambda p: pd.read_sas(p, format='xport', encoding='utf-8')),
                    ('.csv', pd.read_csv)):
        p = os.path.join(raw, cyc, name + ext)
        if os.path.exists(p):
            return fn(p)
    raise FileNotFoundError(os.path.join(raw, cyc, name))


def ckd_epi_2021(scr, age, female):
    k = np.where(female, 0.7, 0.9); a = np.where(female, -0.241, -0.302)
    return 142 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** (-1.200) * 0.9938 ** age * np.where(female, 1.012, 1.0)


def bp_means(d, cyc):
    if cyc in ('H', 'I'):   # auscultatory device; first reading skipped, zeros are not valid readings
        sy = d[['BPXSY2', 'BPXSY3', 'BPXSY4']].replace(0, np.nan).mean(axis=1)
        di = d[['BPXDI2', 'BPXDI3', 'BPXDI4']].replace(0, np.nan).mean(axis=1)
        pu = d['BPXPLS']
    else:                    # oscillometric device, mean of the available readings
        sy = d[['BPXOSY1', 'BPXOSY2', 'BPXOSY3']].mean(axis=1)
        di = d[['BPXODI1', 'BPXODI2', 'BPXODI3']].mean(axis=1)
        pu = d[['BPXOPLS1', 'BPXOPLS2', 'BPXOPLS3']].mean(axis=1)
    return sy, di, pu


def build_cycle(raw, cyc):
    demo = read(raw, cyc, 'DEMO'); bio = read(raw, cyc, 'BIOPRO'); alb = read(raw, cyc, 'ALB_CR')
    bmx = read(raw, cyc, 'BMX'); diq = read(raw, cyc, 'DIQ'); bp = read(raw, cyc, 'BPX' if cyc in ('H', 'I') else 'BPXO')
    wt = {'H': 'WTMEC2YR', 'I': 'WTMEC2YR', 'P': 'WTMECPRP', 'L': 'WTMEC2YR'}[cyc]
    d = demo[['SEQN', 'RIAGENDR', 'RIDAGEYR', 'RIDEXPRG', 'INDFMPIR', 'RIDRETH3', wt]].rename(columns={wt: 'weight'})
    d = d[d.RIDAGEYR >= 18]
    d = d.merge(bio[['SEQN', 'LBXSCR'] + list(LABS)], on='SEQN', how='inner').merge(alb[['SEQN', 'URDACT']], on='SEQN', how='inner')
    d = d.merge(bmx[['SEQN', 'BMXBMI', 'BMXWAIST']], on='SEQN', how='left').merge(bp, on='SEQN', how='left').merge(diq[['SEQN', 'DIQ010']], on='SEQN', how='left')
    n_before = len(d)
    d = d[d.LBXSCR.notna() & d.URDACT.notna()]
    n_lab = len(d)
    d = d[d.RIDEXPRG.fillna(2) != 1]
    female = (d.RIAGENDR == 2).values
    d['egfr'] = ckd_epi_2021(d.LBXSCR.values, d.RIDAGEYR.values, female)
    d['CKD'] = ((d.egfr < 60) | (d.URDACT >= 30)).astype(int)
    d['sex_female'] = female.astype(int)
    d['sbp'], d['dbp'], d['pulse'] = bp_means(d, cyc)
    d['diabetes'] = d.DIQ010.map({1: 1, 2: 0, 3: 0.5})
    d = d.rename(columns={**BASE, **LABS})
    d['cycle'] = cyc; d['race'] = d.RIDRETH3.astype('Int64')
    d['scr'] = d.LBXSCR; d['acr'] = d.URDACT
    out = d[FEATURES + ['CKD', 'cycle', 'race', 'weight', 'egfr', 'scr', 'acr', 'SEQN']].reset_index(drop=True)
    info = dict(cycle=cyc, years=CYCLES[cyc][0], adults_with_creatinine_and_acr=int(n_lab), after_pregnancy_exclusion=int(len(out)),
                ckd=int(out.CKD.sum()), prevalence=float(out.CKD.mean()), low_egfr=int((out.egfr < 60).sum()), high_acr=int((out.acr >= 30).sum()),
                both=int(((out.egfr < 60) & (out.acr >= 30)).sum()), missing_cells=float(out[FEATURES].isna().mean().mean()),
                rows_with_gaps=int(out[FEATURES].isna().any(axis=1).sum()), median_age=float(out.age.median()))
    return out, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--out', default='data')
    ap.add_argument('--cycles', default='L', help='comma-separated NHANES cycles to build (H, I, P, L); the paper uses L, 2021-2023')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    frames, infos = [], []
    for cyc in a.cycles.split(','):
        d, i = build_cycle(a.raw, cyc); frames.append(d); infos.append(i); print(i)
    name = 'nhanes_2021_2023.csv' if a.cycles == 'L' else 'nhanes_cycles_' + a.cycles.replace(',', '') + '.csv'
    pd.concat(frames, ignore_index=True).to_csv(os.path.join(a.out, name), index=False)
    json.dump(infos, open(os.path.join(a.out, 'nhanes_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
