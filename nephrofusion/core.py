"""Core library: preprocessing, base models, gate, metrics. All fitting happens on training data only."""
import os, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, log_loss,
                             accuracy_score, f1_score, matthews_corrcoef, confusion_matrix)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings('ignore')
NT = int(os.environ.get('NTHREADS', '1'))
torch.set_num_threads(NT)

CFG = {
    'uci':    dict(ep_nn=80, bs=32,  ep_tab=60, bs_tab=64,  vbs=32),
    'nhanes': dict(ep_nn=25, bs=256, ep_tab=25, bs_tab=512, vbs=128),
    'big':    dict(ep_nn=20, bs=512, ep_tab=20, bs_tab=1024, vbs=256),   # 15k+ training rows (leave-one-cycle-out)
}

def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ----------------------------------------------------------------- preprocessing
class Prep:
    """Median/mode imputation + quantile-normal (continuous) or standard (binary) scaling.
    Also keeps the raw NaN matrix for tree models and a missing-value mask."""
    def fit(self, X):
        X = np.asarray(X, float)
        self.binary = np.array([len(np.unique(c[~np.isnan(c)])) <= 3 for c in X.T])
        self.fill = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            col = X[:, j]; col = col[~np.isnan(col)]
            if self.binary[j]:
                v, c = np.unique(col, return_counts=True); self.fill[j] = v[c.argmax()]
            else:
                self.fill[j] = np.median(col)
        Xi = self._impute(X)
        self.qt = QuantileTransformer(n_quantiles=min(200, len(X)), output_distribution='normal', random_state=0)
        self.ss = StandardScaler()
        if (~self.binary).any(): self.qt.fit(Xi[:, ~self.binary])
        if self.binary.any(): self.ss.fit(Xi[:, self.binary])
        return self
    def _impute(self, X):
        Xi = X.copy(); idx = np.where(np.isnan(Xi)); Xi[idx] = self.fill[idx[1]]; return Xi
    def transform(self, X):
        X = np.asarray(X, float); M = np.isnan(X).astype(np.float32); Xi = self._impute(X)
        out = np.zeros_like(Xi)
        if (~self.binary).any(): out[:, ~self.binary] = self.qt.transform(Xi[:, ~self.binary])
        if self.binary.any(): out[:, self.binary] = self.ss.transform(Xi[:, self.binary])
        return out.astype(np.float32), M

# ----------------------------------------------------------------- neural nets
class FTT(nn.Module):
    """FT-Transformer style encoder. miss_aware=True gives RenalFormer (learned missing tokens)."""
    def __init__(self, nf, d=32, layers=2, heads=4, ff=64, drop=0.1, miss_aware=False):
        super().__init__()
        self.w = nn.Parameter(torch.randn(nf, d) * 0.3); self.b = nn.Parameter(torch.zeros(nf, d))
        self.miss_aware = miss_aware
        if miss_aware: self.m = nn.Parameter(torch.randn(nf, d) * 0.3)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, 1)
    def forward(self, x, m):
        tok = x.unsqueeze(-1) * self.w + self.b
        if self.miss_aware: tok = tok + m.unsqueeze(-1) * self.m
        h = self.enc(torch.cat([self.cls.expand(len(x), -1, -1), tok], 1))[:, 0]
        return self.head(self.norm(h)).squeeze(-1)

class MLP(nn.Module):
    def __init__(self, nf, h=64, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nf, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))
    def forward(self, x, m): return self.net(x).squeeze(-1)

class TabMMini(nn.Module):
    """Re-implementation of TabM-mini: k MLP members that share weights, differ by input scaling and output head."""
    def __init__(self, nf, k=8, h=64, drop=0.1):
        super().__init__()
        self.k = k
        self.R = nn.Parameter(torch.sign(torch.randn(k, nf)))
        self.l1 = nn.Linear(nf, h); self.l2 = nn.Linear(h, h); self.drop = nn.Dropout(drop)
        self.heads = nn.Parameter(torch.randn(k, h) * 0.1); self.hb = nn.Parameter(torch.zeros(k))
    def forward(self, x, m, members=False):
        z = x.unsqueeze(1) * self.R                      # B,k,F
        z = self.drop(F.relu(self.l1(z))); z = self.drop(F.relu(self.l2(z)))
        out = (z * self.heads).sum(-1) + self.hb          # B,k
        return out if members else out   # members' logits; caller averages

class TorchClf:
    def __init__(self, kind, nf, cfg, seed=0, token_drop=0.0):
        self.kind, self.nf, self.cfg, self.seed, self.td = kind, nf, cfg, seed, token_drop
    def _build(self):
        torch.manual_seed(self.seed)
        if self.kind == 'ftt': return FTT(self.nf, miss_aware=False)
        if self.kind == 'renal': return FTT(self.nf, miss_aware=True)
        if self.kind == 'mlp': return MLP(self.nf)
        if self.kind == 'tabm': return TabMMini(self.nf)
    def fit(self, X, M, y):
        net = self._build(); self.net = net
        c = self.cfg; ep, bs = c['ep_nn'], c['bs']
        lr = {'ftt': 2e-3, 'renal': 2e-3, 'mlp': 3e-3, 'tabm': 3e-3}[self.kind]
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        n = len(X); steps = ep * int(np.ceil(n / bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
        Xt, Mt, yt = torch.tensor(X), torch.tensor(M), torch.tensor(y, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        net.train()
        for _ in range(ep):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                if len(idx) < 2: continue
                xb, mb, yb = Xt[idx], Mt[idx], yt[idx]
                if self.td > 0:
                    drop = (torch.rand_like(xb) < self.td) & (mb == 0)
                    xb = xb.masked_fill(drop, 0.0); mb = torch.clamp(mb + drop.float(), max=1.0)
                out = net(xb, mb)
                if self.kind == 'tabm': loss = F.binary_cross_entropy_with_logits(out, yb.unsqueeze(1).expand_as(out))
                else: loss = F.binary_cross_entropy_with_logits(out, yb)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sched.step()
        return self
    @torch.no_grad()
    def decision(self, X, M):
        self.net.eval(); out = self.net(torch.tensor(X), torch.tensor(M))
        if self.kind == 'tabm': out = torch.logit(torch.sigmoid(out).mean(1).clamp(1e-5, 1 - 1e-5))
        return out.numpy()
    def predict_proba1(self, X, M): return sigmoid(self.decision(X, M))

# ----------------------------------------------------------------- tree / classic models (NaN-native for trees)
def make_tree(name, seed=0):
    if name == 'XGBoost':
        return xgb.XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                                 reg_lambda=2, tree_method='hist', n_jobs=NT, random_state=seed, eval_metric='logloss', verbosity=0)
    if name == 'LightGBM':
        return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=2, verbose=-1, n_jobs=NT, random_state=seed)
    if name == 'CatBoost':
        return CatBoostClassifier(iterations=300, depth=5, learning_rate=0.06, l2_leaf_reg=3, verbose=0, thread_count=NT,
                                  random_seed=seed, allow_writing_files=False)
    if name == 'RandomForest':
        return RandomForestClassifier(n_estimators=300, max_features='sqrt', n_jobs=NT, random_state=seed)
    if name == 'ExtraTrees':
        return ExtraTreesClassifier(n_estimators=300, max_features='sqrt', n_jobs=NT, random_state=seed)

def make_classic(name, seed=0):
    if name == 'LogReg': return LogisticRegression(C=1.0, max_iter=3000)
    if name == 'SVM-RBF': return SVC(C=2.0, gamma='scale', probability=True, random_state=seed)
    if name == 'kNN': return KNeighborsClassifier(n_neighbors=9, weights='distance')
    if name == 'AdaBoost': return AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=seed)

TREES = ['RandomForest', 'ExtraTrees', 'XGBoost', 'LightGBM', 'CatBoost']
CLASSIC = ['LogReg', 'SVM-RBF', 'kNN', 'AdaBoost']
EXPERTS = ['CatBoost', 'XGBoost', 'LightGBM', 'RandomForest', 'RenalFormer', 'TabM-mini']

class Fitted:
    """Holds all models fitted on one training set, can predict from raw (NaN-containing) matrices."""
    def __init__(self): self.m = {}
    def fit(self, Xraw, y, ds, seed, names):
        self.ds, self.cfg = ds, CFG[ds]; self.prep = Prep().fit(Xraw)
        Xi, M = self.prep.transform(Xraw); nf = Xraw.shape[1]
        for nm in names:
            if nm in TREES:
                mdl = make_tree(nm, seed); mdl.fit(Xraw, y); self.m[nm] = ('raw', mdl)
            elif nm in CLASSIC:
                mdl = make_classic(nm, seed); mdl.fit(Xi, y); self.m[nm] = ('imp', mdl)
            elif nm == 'MLP': self.m[nm] = ('nn', TorchClf('mlp', nf, self.cfg, seed).fit(Xi, M, y))
            elif nm == 'FT-Transformer': self.m[nm] = ('nn', TorchClf('ftt', nf, self.cfg, seed).fit(Xi, M, y))
            elif nm == 'TabM-mini': self.m[nm] = ('nn', TorchClf('tabm', nf, self.cfg, seed).fit(Xi, M, y))
            elif nm == 'RenalFormer': self.m[nm] = ('nn', TorchClf('renal', nf, self.cfg, seed, token_drop=0.1).fit(Xi, M, y))
            elif nm == 'TabNet':
                from pytorch_tabnet.tab_model import TabNetClassifier
                c = self.cfg
                mdl = TabNetClassifier(n_d=8, n_a=8, n_steps=3, gamma=1.3, lambda_sparse=1e-3, seed=seed, verbose=0,
                                       optimizer_params=dict(lr=2e-2), device_name='cpu')
                mdl.fit(Xi, y, max_epochs=c['ep_tab'], batch_size=c['bs_tab'], virtual_batch_size=c['vbs'], patience=0, drop_last=False)
                self.m[nm] = ('tabnet', mdl)
        return self
    def predict(self, Xraw, name):
        kind, mdl = self.m[name]
        if kind == 'raw': return mdl.predict_proba(Xraw)[:, 1]
        Xi, M = self.prep.transform(Xraw)
        if kind == 'imp': return mdl.predict_proba(Xi)[:, 1]
        if kind == 'nn': return mdl.predict_proba1(Xi, M)
        if kind == 'tabnet': return mdl.predict_proba(Xi)[:, 1]
    def logit(self, Xraw, name): return logit(self.predict(Xraw, name))

# ----------------------------------------------------------------- NephroFusion head
class Gate(nn.Module):
    def __init__(self, nf, k, h=16):
        super().__init__()
        self.l1 = nn.Linear(nf, h); self.l2 = nn.Linear(h, k)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)   # start from uniform weights
    def forward(self, x): return F.softmax(self.l2(F.relu(self.l1(x))), -1)

def fit_gate(Z, X, y, seed=0, steps=300, lr=0.02, wd=1e-2, kl=0.05):
    torch.manual_seed(seed)
    g = Gate(X.shape[1], Z.shape[1]); opt = torch.optim.Adam(g.parameters(), lr=lr, weight_decay=wd)
    Zt, Xt, yt = torch.tensor(Z, dtype=torch.float32), torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    k = Z.shape[1]
    for _ in range(steps):
        w = g(Xt); z = (w * Zt).sum(1)
        loss = F.binary_cross_entropy_with_logits(z, yt) + kl * (w * (torch.log(w + 1e-8) + np.log(k))).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return g

@torch.no_grad()
def gate_apply(g, Z, X):
    w = g(torch.tensor(X)).numpy(); return (w * Z).sum(1), w

def fit_temperature(z, y):
    def nll(lt):
        p = np.clip(sigmoid(z / np.exp(lt)), 1e-7, 1 - 1e-7); return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-2, 3), method='bounded').x))

def fuse(variant, Z_tr, X_tr, y_tr, Z_te, X_te, cols, seed=0):
    """Fusion variants evaluated from cached expert logits. cols = indices of experts to use."""
    Ztr, Zte = Z_tr[:, cols], Z_te[:, cols]
    if variant == 'gate':      # full NephroFusion: gate + temperature
        g = fit_gate(Ztr, X_tr, y_tr, seed); ztr, _ = gate_apply(g, Ztr, X_tr); zte, w = gate_apply(g, Zte, X_te)
        T = fit_temperature(ztr, y_tr); return sigmoid(zte / T), w
    if variant == 'gate_nocal':
        g = fit_gate(Ztr, X_tr, y_tr, seed); zte, w = gate_apply(g, Zte, X_te); return sigmoid(zte), w
    if variant == 'mean':
        return sigmoid(Zte.mean(1)), None
    if variant == 'lr':
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr, y_tr); return lr.predict_proba(Zte)[:, 1], None
    raise ValueError(variant)

# ----------------------------------------------------------------- metrics
def ece_score(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[0], q[-1] = -1e-9, 1 + 1e-9
    e = 0.0
    for a, b in zip(q[:-1], q[1:]):
        m = (p > a) & (p <= b)
        if m.sum(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def youden_threshold(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p); return thr[np.argmax(tpr - fpr)]

def metrics(y, p, thr=None):
    if thr is None: thr = youden_threshold(y, p)
    yh = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), acc=accuracy_score(y, yh), f1=f1_score(y, yh),
                sens=sens, spec=spec, bacc=(sens + spec) / 2, mcc=matthews_corrcoef(y, yh), brier=brier_score_loss(y, p),
                ece=ece_score(y, p), thr=float(thr), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

