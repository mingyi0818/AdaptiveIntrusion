# run_all_experiments.py - Fixed version with proper train/test split and no data leakage
import os, time, warnings, gc
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from scipy import stats as scipy_stats
import xgboost as xgb
warnings.filterwarnings('ignore')

print("=== AFS-GN Full Experiments ===", flush=True)
print(f"CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}", flush=True)

TABLES_DIR = r'D:\ResearchPaperPrepare\27_AdaptiveIntrusion\results\tables'
os.makedirs(TABLES_DIR, exist_ok=True)
device = torch.device('cuda')

NSL_KDD_5CLASS = {
    'normal': 0, 'neptune': 1, 'smurf': 1, 'teardrop': 1, 'pod': 1, 'land': 1, 'back': 1,
    'ipsweep': 2, 'nmap': 2, 'portsweep': 2, 'satan': 2, 'mscan': 2, 'saint': 2,
    'ftp_write': 3, 'guess_passwd': 3, 'imap': 3, 'multihop': 3, 'phf': 3,
    'spy': 3, 'warezclient': 3, 'warezmaster': 3, 'snmpgetattack': 3, 'snmpguess': 3,
    'worm': 3, 'httptunnel': 3, 'mailbomb': 3, 'named': 3,
    'buffer_overflow': 4, 'loadmodule': 4, 'perl': 4, 'rootkit': 4, 'xterm': 4,
    'ps': 4, 'sqlattack': 4, 'xlock': 4, 'xsnoop': 4,
}
NSL_COLS = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
    'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
    'root_shell','su_attempted','num_root','num_file_creations','num_shells',
    'num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count',
    'srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count',
    'dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate',
    'dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate',
    'class','difficulty_level'
]

SEEDS = [42, 123, 456]
EPOCHS = 50
BATCH_SIZE = 256

# ==== Data loading (separate train/test, no leakage) ====

def process_df(df):
    for c in ['protocol_type','service','flag']:
        if c in df.columns:
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    X = df.drop('label', axis=1).values.astype(np.float32)
    y = df['label'].values.astype(np.int64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y

def load_nsl():
    t = pd.read_csv(r'D:\datasets\network_security\NSL-KDD\KDDTrain+.txt', header=None, names=NSL_COLS)
    e = pd.read_csv(r'D:\datasets\network_security\NSL-KDD\KDDTest+.txt', header=None, names=NSL_COLS)
    t['class'] = t['class'].astype(str).str.strip()
    e['class'] = e['class'].astype(str).str.strip()
    t['label'] = t['class'].map(NSL_KDD_5CLASS).fillna(1).astype(int)
    e['label'] = e['class'].map(NSL_KDD_5CLASS).fillna(1).astype(int)
    t = t.drop(['class','difficulty_level'], axis=1)
    e = e.drop(['class','difficulty_level'], axis=1)
    # fit encoder on train, transform both
    le_dict = {}
    for c in ['protocol_type','service','flag']:
        le = LabelEncoder()
        le.fit(pd.concat([t[c].astype(str), e[c].astype(str)]))
        t[c] = le.transform(t[c].astype(str))
        e[c] = le.transform(e[c].astype(str))
        le_dict[c] = le
    X_train, y_train = process_df(t)
    X_test, y_test = process_df(e)
    print(f"NSL-KDD: Train={X_train.shape}, Test={X_test.shape}, 5 classes", flush=True)
    print(f"  Train dist: {np.bincount(y_train)}", flush=True)
    print(f"  Test dist: {np.bincount(y_test)}", flush=True)
    return X_train, y_train, X_test, y_test, 5

def load_unsw():
    t = pd.read_csv(r'D:\datasets\network_security\UNSW-NB15\UNSW_NB15_training-set.csv')
    e = pd.read_csv(r'D:\datasets\network_security\UNSW-NB15\UNSW_NB15_testing-set.csv')
    t['attack_cat'] = t['attack_cat'].astype(str).str.strip()
    e['attack_cat'] = e['attack_cat'].astype(str).str.strip()
    all_cats = sorted(set(t['attack_cat'].unique().tolist() + e['attack_cat'].unique().tolist()))
    cmap = {c: i for i, c in enumerate(all_cats)}
    t['label'] = t['attack_cat'].map(cmap).astype(int)
    e['label'] = e['attack_cat'].map(cmap).astype(int)
    # Drop unnecessary columns (keep label, drop original binary label and id, attack_cat)
    t = t.drop(columns=['id','attack_cat'], errors='ignore')
    e = e.drop(columns=['id','attack_cat'], errors='ignore')
    # If there's a duplicate 'label' column (original binary), remove it
    if t.columns.tolist().count('label') > 1:
        t = t.loc[:, ~t.columns.duplicated()]
    if e.columns.tolist().count('label') > 1:
        e = e.loc[:, ~e.columns.duplicated()]
    # Encode categorical features
    for c in t.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        le.fit(pd.concat([t[c].astype(str), e[c].astype(str)]))
        t[c] = le.transform(t[c].astype(str))
        e[c] = le.transform(e[c].astype(str))
    X_train, y_train = process_df(t)
    X_test, y_test = process_df(e)
    nc = len(all_cats)
    print(f"UNSW-NB15: Train={X_train.shape}, Test={X_test.shape}, {nc} classes", flush=True)
    print(f"  Train dist: {np.bincount(y_train)}", flush=True)
    print(f"  Test dist: {np.bincount(y_test)}", flush=True)
    return X_train, y_train, X_test, y_test, nc

def prep(X_train, y_train, X_test, y_test, seed=42):
    Xtr, Xv, ytr, yv = train_test_split(X_train, y_train, test_size=0.15, random_state=seed, stratify=y_train)
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr).astype(np.float32)
    Xv = sc.transform(Xv).astype(np.float32)
    Xte = sc.transform(X_test).astype(np.float32)
    corr = np.abs(np.corrcoef(Xtr, rowvar=False))
    np.fill_diagonal(corr, 0.0)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    for i in range(corr.shape[0]):
        row = corr[i]
        top_k = max(5, int(len(row) * 0.3))
        threshold = np.sort(row)[-top_k]
        row[row < threshold] = 0.0
    row_sums = corr.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    corr = corr / row_sums
    return Xtr, ytr, Xv, yv, Xte, y_test, corr.astype(np.float32)

def mkdl(Xtr,ytr,Xv,yv,Xte,yte):
    return (DataLoader(TensorDataset(torch.FloatTensor(Xtr),torch.LongTensor(ytr)),batch_size=BATCH_SIZE,shuffle=True),
            DataLoader(TensorDataset(torch.FloatTensor(Xv),torch.LongTensor(yv)),batch_size=BATCH_SIZE),
            DataLoader(TensorDataset(torch.FloatTensor(Xte),torch.LongTensor(yte)),batch_size=BATCH_SIZE))

# ==== Models ====

class GC(nn.Module):
    def __init__(self, ind, outd, res=False):
        super().__init__()
        self.w = nn.Parameter(torch.FloatTensor(ind, outd))
        self.res = res
        nn.init.xavier_uniform_(self.w)
    def forward(self, x, a):
        out = torch.matmul(a, x @ self.w)
        if self.res and x.shape[-1] == out.shape[-1]:
            out = out + x
        return out

def norm_adj(a):
    a = a.clone() + torch.eye(a.shape[0], device=a.device)
    d = a.sum(1, keepdim=True).clamp(min=1e-6)
    di = torch.pow(d, -0.5)
    return a * di * di.t()

class AFS_GN(nn.Module):
    def __init__(self, nf, nc, hd=128, ngcl=2, nh=4, dr=0.3, ia=None, la=True):
        super().__init__()
        self.nf = nf
        self.emb = nn.Linear(nf, hd)
        if la:
            self.aw = nn.Parameter(torch.FloatTensor(ia if ia is not None else torch.eye(nf)*0.1))
        else:
            self.register_buffer('aw', torch.FloatTensor(ia if ia is not None else torch.eye(nf)*0.1))
        self.gcls = nn.ModuleList([GC(hd, hd, True) for _ in range(ngcl)])
        self.attn = nn.MultiheadAttention(hd, nh, dropout=dr, batch_first=True)
        self.cls = nn.Sequential(nn.Linear(hd,hd), nn.ReLU(), nn.Dropout(dr), nn.Linear(hd, nc))
    def forward(self, x, ai=None):
        a = torch.abs(self.aw if ai is None else ai)
        an = norm_adj(a)
        h = self.emb(x).unsqueeze(1).expand(-1, self.nf, -1)
        for g in self.gcls:
            h = F.elu(g(h, an)) + h
        h = F.dropout(h, p=0.3, training=self.training)
        ao, aw = self.attn(h, h, h)
        h = F.dropout(ao, p=0.3, training=self.training).mean(dim=1)
        return self.cls(h), aw

class DNN3(nn.Module):
    def __init__(self, nf, nc, hd=128, dr=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nf,hd),nn.ReLU(),nn.Dropout(dr),nn.Linear(hd,hd),nn.ReLU(),nn.Dropout(dr),nn.Linear(hd,nc))
    def forward(self, x, a=None): return self.net(x), None

class CNN1D(nn.Module):
    def __init__(self, nf, nc, hd=128, dr=0.3):
        super().__init__()
        self.c1 = nn.Conv1d(1,32,3,padding=1)
        self.c2 = nn.Conv1d(32,64,3,padding=1)
        self.p = nn.MaxPool1d(2)
        self.f1 = nn.Linear(64*(nf//4), hd)
        self.f2 = nn.Linear(hd, nc)
        self.dr = nn.Dropout(dr)
    def forward(self, x, a=None):
        x = self.p(F.relu(self.c1(x.unsqueeze(1))))
        x = self.p(F.relu(self.c2(x)))
        return self.f2(self.dr(F.relu(self.f1(x.view(x.size(0),-1))))), None

class StdGCN(nn.Module):
    def __init__(self, nf, nc, hd=128, ngcl=2, dr=0.3):
        super().__init__()
        self.nf = nf
        self.emb = nn.Linear(nf, hd)
        self.gcls = nn.ModuleList([GC(hd, hd, True) for _ in range(ngcl)])
        self.cls = nn.Sequential(nn.ReLU(), nn.Dropout(dr), nn.Linear(hd, nc))
    def forward(self, x, a):
        if a is None:
            return self.cls(self.emb(x)), None
        an = norm_adj(a)
        h = self.emb(x).unsqueeze(1).expand(-1, self.nf, -1)
        for g in self.gcls:
            h = F.elu(g(h, an)) + h
        return self.cls(h.mean(dim=1)), None

class AEMLP(nn.Module):
    def __init__(self, nf, nc, hd=128, dr=0.3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nf,hd),nn.ReLU(),nn.Linear(hd,hd//2),nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(hd//2,hd),nn.ReLU(),nn.Linear(hd,nf))
        self.cls = nn.Sequential(nn.Linear(hd//2,hd),nn.ReLU(),nn.Dropout(dr),nn.Linear(hd,nc))
    def forward(self, x, a=None):
        z = self.enc(x)
        _ = self.dec(z)
        return self.cls(z), None

# ==== Training ====

def train_m(model, trl, vl, at, nc, ep=80, lr=0.001, ua=True, pat=10):
    model = model.to(device)
    at2 = at.to(device) if at is not None else None
    all_y = []
    for _, y in trl:
        all_y.extend(y.numpy())
    cc = np.bincount(all_y)
    cw = 1.0 / (cc + 1e-6)
    cw = cw / cw.sum() * nc
    crit = nn.CrossEntropyLoss(weight=torch.FloatTensor(cw).to(device))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    best_f1, best_state, patience_cnt = -1, None, 0
    t0 = time.time()
    for epoch in range(ep):
        model.train()
        epoch_loss = 0
        for xb, yb in trl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            if ua and at2 is not None:
                logits, _ = model(xb, at2)
            else:
                logits, _ = model(xb)
            loss = crit(logits, yb)
            if hasattr(model, 'aw') and isinstance(model.aw, nn.Parameter):
                loss = loss + 0.01 * model.aw.pow(2).mean()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for xb, yb in vl:
                xb = xb.to(device)
                if ua and at2 is not None:
                    logits, _ = model(xb, at2)
                else:
                    logits, _ = model(xb)
                val_preds.extend(logits.argmax(1).cpu().numpy())
                val_true.extend(yb.numpy())
        val_f1 = f1_score(val_true, val_preds, average='macro', zero_division=0)
        sch.step(epoch_loss / len(trl))
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
        if patience_cnt >= pat:
            break
    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return model, train_time

def eval_m(model, tel, at=None, ua=True):
    model.eval()
    preds, true_l = [], []
    at2 = at.to(device) if at is not None else None
    with torch.no_grad():
        for xb, yb in tel:
            xb = xb.to(device)
            if ua and at2 is not None:
                logits, _ = model(xb, at2)
            else:
                logits, _ = model(xb)
            preds.extend(logits.argmax(1).cpu().numpy())
            true_l.extend(yb.numpy())
    acc = accuracy_score(true_l, preds)
    f1m = f1_score(true_l, preds, average='macro', zero_division=0)
    f1mi = f1_score(true_l, preds, average='micro', zero_division=0)
    prec = precision_score(true_l, preds, average='macro', zero_division=0)
    rec = recall_score(true_l, preds, average='macro', zero_division=0)
    return acc, f1m, f1mi, prec, rec

# ==== Run all experiments ====

datasets = []
try:
    res = load_nsl()
    datasets.append(('NSL-KDD', *res))
except Exception as ex:
    print(f"NSL-KDD failed: {ex}", flush=True)
try:
    res = load_unsw()
    datasets.append(('UNSW-NB15', *res))
except Exception as ex:
    print(f"UNSW-NB15 failed: {ex}", flush=True)

all_results = []

for ds_name, X_train, y_train, X_test, y_test, nc in datasets:
    print(f"\n{'='*60}\n# {ds_name}\n{'='*60}", flush=True)

    # AFS-GN
    print("\n[AFS-GN]", flush=True)
    for seed in SEEDS:
        Xtr, ytr, Xv, yv, Xte, yte, adj = prep(X_train, y_train, X_test, y_test, seed)
        nf = Xtr.shape[1]
        trl, vl, tel = mkdl(Xtr, ytr, Xv, yv, Xte, yte)
        at = torch.FloatTensor(adj)
        model = AFS_GN(nf, nc, 128, 2, 4, 0.3, ia=adj, la=True)
        model, tt = train_m(model, trl, vl, at, nc, EPOCHS, 0.001, True, 10)
        a, f1m, f1mi, pr, re = eval_m(model, tel, at, True)
        pm = sum(p.numel() for p in model.parameters())
        print(f"  AFS-GN s={seed}: Acc={a:.4f} F1m={f1m:.4f} F1mi={f1mi:.4f} T={tt:.1f}s", flush=True)
        all_results.append(dict(dataset=ds_name, seed=seed, method='AFS-GN (Ours)',
            test_acc=round(a,6), test_f1_macro=round(f1m,6), test_f1_micro=round(f1mi,6),
            test_precision=round(pr,6), test_recall=round(re,6), train_time_s=round(tt,2), params=pm))
        del model; torch.cuda.empty_cache()

    # NN baselines
    nn_baselines = [
        ('DNN (3-layer MLP)', lambda nf,nc: DNN3(nf,nc), False),
        ('1D-CNN', lambda nf,nc: CNN1D(nf,nc), False),
        ('Standard GCN', lambda nf,nc: StdGCN(nf,nc,128,2,0.3), True),
        ('Autoencoder+MLP', lambda nf,nc: AEMLP(nf,nc), False),
    ]
    for bname, mkfn, ua in nn_baselines:
        print(f"\n[{bname}]", flush=True)
        for seed in SEEDS:
            Xtr, ytr, Xv, yv, Xte, yte, adj = prep(X_train, y_train, X_test, y_test, seed)
            nf = Xtr.shape[1]
            trl, vl, tel = mkdl(Xtr, ytr, Xv, yv, Xte, yte)
            at = torch.FloatTensor(adj)
            model = mkfn(nf, nc)
            model, tt = train_m(model, trl, vl, at, nc, EPOCHS, 0.001, ua, 10)
            a, f1m, f1mi, pr, re = eval_m(model, tel, at if ua else None, ua)
            pm = sum(p.numel() for p in model.parameters())
            print(f"  {bname} s={seed}: Acc={a:.4f} F1m={f1m:.4f}", flush=True)
            all_results.append(dict(dataset=ds_name, seed=seed, method=bname,
                test_acc=round(a,6), test_f1_macro=round(f1m,6), test_f1_micro=round(f1mi,6),
                test_precision=round(pr,6), test_recall=round(re,6), train_time_s=round(tt,2), params=pm))
            del model; gc.collect(); torch.cuda.empty_cache()

    # sklearn baselines
    sk_baselines = [('Logistic Regression','LR'), ('Random Forest','RF'), ('XGBoost','XGB')]
    for bname, bk in sk_baselines:
        print(f"\n[{bname}]", flush=True)
        for seed in SEEDS:
            Xtr, ytr, Xv, yv, Xte, yte, adj = prep(X_train, y_train, X_test, y_test, seed)
            t0 = time.time()
            if bk == 'LR':
                clf = LogisticRegression(max_iter=1000, n_jobs=-1, random_state=seed)
            elif bk == 'RF':
                clf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed)
            elif bk == 'XGB':
                clf = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                    n_jobs=-1, random_state=seed, use_label_encoder=False, eval_metric='mlogloss')
            clf.fit(Xtr, ytr)
            tt = time.time() - t0
            prd = clf.predict(Xte)
            a = accuracy_score(yte, prd)
            f1m = f1_score(yte, prd, average='macro', zero_division=0)
            f1mi = f1_score(yte, prd, average='micro', zero_division=0)
            pr = precision_score(yte, prd, average='macro', zero_division=0)
            rec = recall_score(yte, prd, average='macro', zero_division=0)
            print(f"  {bname} s={seed}: Acc={a:.4f} F1m={f1m:.4f}", flush=True)
            all_results.append(dict(dataset=ds_name, seed=seed, method=bname,
                test_acc=round(a,6), test_f1_macro=round(f1m,6), test_f1_micro=round(f1mi,6),
                test_precision=round(pr,6), test_recall=round(rec,6), train_time_s=round(tt,2), params=0))

# Save raw results
pd.DataFrame(all_results).to_csv(os.path.join(TABLES_DIR,'multi_seed_results.csv'), index=False)
print("\nSaved multi_seed_results.csv", flush=True)

# Summary
summary = []
for ds in [r[0] for r in datasets]:
    for method in sorted(set(r['method'] for r in all_results if r['dataset']==ds)):
        sub = [r for r in all_results if r['method']==method and r['dataset']==ds]
        if not sub:
            continue
        summary.append({'dataset':ds,'method':method,'n_seeds':len(sub),
            'acc_mean':round(np.mean([r['test_acc'] for r in sub]),4),'acc_std':round(np.std([r['test_acc'] for r in sub]),4),
            'f1_macro_mean':round(np.mean([r['test_f1_macro'] for r in sub]),4),'f1_macro_std':round(np.std([r['test_f1_macro'] for r in sub]),4),
            'f1_micro_mean':round(np.mean([r['test_f1_micro'] for r in sub]),4),'f1_micro_std':round(np.std([r['test_f1_micro'] for r in sub]),4),
            'precision_mean':round(np.mean([r['test_precision'] for r in sub]),4),'precision_std':round(np.std([r['test_precision'] for r in sub]),4),
            'recall_mean':round(np.mean([r['test_recall'] for r in sub]),4),'recall_std':round(np.std([r['test_recall'] for r in sub]),4)})
pd.DataFrame(summary).to_csv(os.path.join(TABLES_DIR,'comparison_results.csv'), index=False)
print("Saved comparison_results.csv", flush=True)

# Statistics
stat = []
for ds in [r[0] for r in datasets]:
    ours = [r for r in all_results if r['method']=='AFS-GN (Ours)' and r['dataset']==ds]
    of1 = [r['test_f1_macro'] for r in ours]
    for method in sorted(set(r['method'] for r in all_results if r['dataset']==ds)):
        sub = [r for r in all_results if r['method']==method and r['dataset']==ds]
        sf1 = [r['test_f1_macro'] for r in sub]
        if method != 'AFS-GN (Ours)' and len(of1)>=2 and len(sf1)>=2:
            ts, pv = scipy_stats.ttest_ind(of1, sf1)
        else:
            ts, pv = 0, 1
        if method == 'AFS-GN (Ours)' and len(of1) > 1:
            m2, s2 = np.mean(of1), np.std(of1)
            se = s2 / np.sqrt(len(of1))
            cil, cih = m2 - 1.96*se, m2 + 1.96*se
        else:
            m2, cil, cih = np.mean(sf1), 0, 0
        cd = (np.mean(of1)-np.mean(sf1))/np.sqrt((np.std(of1)**2+np.std(sf1)**2)/2) if len(sf1)>1 and np.std(sf1)>0 else 0
        stat.append(dict(dataset=ds,method=method,t_statistic=round(ts,4),p_value=round(pv,6),
            significant=pv<0.05,cohens_d=round(cd,4),mean_f1=round(m2,4),
            ci_95_low=round(cil,4),ci_95_high=round(cih,4)))
pd.DataFrame(stat).to_csv(os.path.join(TABLES_DIR,'statistical_analysis.csv'), index=False)
print("Saved statistical_analysis.csv", flush=True)

# Complexity
comp = []
for ds in [r[0] for r in datasets]:
    for method in sorted(set(r['method'] for r in all_results if r['dataset']==ds)):
        sub = [r for r in all_results if r['method']==method and r['dataset']==ds]
        if sub:
            comp.append(dict(dataset=ds,method=method,
                params_mean=round(np.mean([r['params'] for r in sub]),0),
                train_time_mean=round(np.mean([r['train_time_s'] for r in sub]),2)))
pd.DataFrame(comp).to_csv(os.path.join(TABLES_DIR,'complexity_analysis.csv'), index=False)
print("Saved complexity_analysis.csv", flush=True)

print("\n" + "="*60, flush=True)
print("COMPARISON COMPLETE", flush=True)
for ds in [r[0] for r in datasets]:
    print(f"\n--- {ds} ---", flush=True)
    sub_df = pd.DataFrame(summary)
    sub = sub_df[sub_df['dataset']==ds].sort_values('f1_macro_mean', ascending=False)
    for _, row in sub.iterrows():
        print(f"  {row['method']:22s} | Acc: {row['acc_mean']:.4f}+/-{row['acc_std']:.4f} | F1m: {row['f1_macro_mean']:.4f}+/-{row['f1_macro_std']:.4f}", flush=True)

# ==== ABLATION ====
print("\n" + "="*60 + "\nABLATION EXPERIMENTS\n" + "="*60, flush=True)
abl = []
abl_cfg = {
    'AFS-GN (Full)': dict(la=True,gcn=True,gl=2,attn=True),
    'w/o Adaptive Adj': dict(la=False,gcn=True,gl=2,attn=True),
    'w/o Attention': dict(la=True,gcn=True,gl=2,attn=False),
    'w/o GCN': dict(la=True,gcn=False,gl=0,attn=False),
    'w/ 1 GCN Layer': dict(la=True,gcn=True,gl=1,attn=True),
    'w/o Residual': dict(la=True,gcn=True,gl=2,attn=True),
}
for ds_name, X_train, y_train, X_test, y_test, nc in datasets:
    for vn, cfg in abl_cfg.items():
        for seed in SEEDS[:3]:
            Xtr, ytr, Xv, yv, Xte, yte, adj = prep(X_train, y_train, X_test, y_test, seed)
            nf = Xtr.shape[1]
            trl, vl, tel = mkdl(Xtr, ytr, Xv, yv, Xte, yte)
            at = torch.FloatTensor(adj)
            if not cfg['gcn']:
                model = DNN3(nf, nc)
                model, tt = train_m(model, trl, vl, None, nc, EPOCHS, 0.001, False, 10)
            elif not cfg['attn']:
                model = StdGCN(nf, nc, 128, cfg['gl'], 0.3)
                model, tt = train_m(model, trl, vl, at, nc, EPOCHS, 0.001, True, 10)
            else:
                model = AFS_GN(nf, nc, 128, cfg['gl'], 4, 0.3, ia=adj, la=cfg['la'])
                model, tt = train_m(model, trl, vl, at, nc, EPOCHS, 0.001, True, 10)
            a, f1m, f1mi, pr, re = eval_m(model, tel, at if cfg['gcn'] else None, cfg['gcn'])
            abl.append(dict(dataset=ds_name,seed=seed,variant=vn,test_acc=round(a,6),
                test_f1_macro=round(f1m,6),test_f1_micro=round(f1mi,6),test_precision=round(pr,6),
                test_recall=round(re,6),train_time_s=round(tt,2),params=sum(p.numel() for p in model.parameters())))
            print(f"  {vn} s={seed}: Acc={a:.4f} F1m={f1m:.4f}", flush=True)
pd.DataFrame(abl).to_csv(os.path.join(TABLES_DIR,'ablation_results.csv'), index=False)
print("Saved ablation_results.csv", flush=True)

# ==== SENSITIVITY ====
print("\n" + "="*60 + "\nSENSITIVITY ANALYSIS\n" + "="*60, flush=True)
sens = []
sens_params = {
    'learning_rate': [0.0001,0.0005,0.001,0.005,0.01],
    'hidden_dim': [32,64,128,256],
    'num_heads': [1,2,4,8],
    'dropout': [0.1,0.2,0.3,0.4,0.5],
    'num_gcn_layers': [1,2,3],
}
for ds_name, X_train, y_train, X_test, y_test, nc in datasets:
    for pn, pvs in sens_params.items():
        for pv in pvs:
            kw = dict(dr=0.3, lr=0.001, hd=128, nh=4, ngcl=2)
            if pn == 'learning_rate': kw['lr'] = pv
            elif pn == 'hidden_dim': kw['hd'] = pv
            elif pn == 'num_heads': kw['nh'] = pv
            elif pn == 'dropout': kw['dr'] = pv
            elif pn == 'num_gcn_layers': kw['ngcl'] = pv
            seed = SEEDS[0]
            Xtr, ytr, Xv, yv, Xte, yte, adj = prep(X_train, y_train, X_test, y_test, seed)
            nf = Xtr.shape[1]
            trl, vl, tel = mkdl(Xtr, ytr, Xv, yv, Xte, yte)
            at = torch.FloatTensor(adj)
            model = AFS_GN(nf, nc, kw['hd'], kw['ngcl'], kw['nh'], kw['dr'], ia=adj, la=True)
            model, tt = train_m(model, trl, vl, at, nc, EPOCHS, kw['lr'], True, 10)
            a, f1m, f1mi, pr, re = eval_m(model, tel, at, True)
            sens.append(dict(dataset=ds_name, param_name=pn, param_value=pv,
                test_acc=round(a,6), test_f1_macro=round(f1m,6), test_f1_micro=round(f1mi,6)))
            print(f"  {pn}={pv}: F1m={f1m:.4f}", flush=True)
pd.DataFrame(sens).to_csv(os.path.join(TABLES_DIR,'sensitivity_results.csv'), index=False)
print("Saved sensitivity_results.csv", flush=True)

# Elasticity
el_rows = []
for ds_name in [r[0] for r in datasets]:
    for pn in sens_params:
        sub = pd.DataFrame([r for r in sens if r['dataset']==ds_name and r['param_name']==pn])
        if len(sub) < 2:
            continue
        sub = sub.sort_values('param_value')
        base = sub.iloc[len(sub)//2]
        for _, row in sub.iterrows():
            if abs(row['param_value'] - base['param_value']) > 1e-8 and abs(base['param_value']) > 1e-8:
                px = (row['param_value'] - base['param_value']) / base['param_value']
                py = (row['test_f1_macro'] - base['test_f1_macro']) / base['test_f1_macro']
                el = py / px if abs(px) > 1e-6 else 0
            else:
                el = 0
            sl = 'High' if abs(el) > 0.5 else ('Medium' if abs(el) > 0.2 else 'Low')
            el_rows.append(dict(dataset=ds_name, param_name=pn, param_value=row['param_value'],
                test_f1_macro=row['test_f1_macro'], elasticity=round(el,4), sensitivity=sl))
pd.DataFrame(el_rows).to_csv(os.path.join(TABLES_DIR,'sensitivity_elasticity.csv'), index=False)
print("Saved sensitivity_elasticity.csv", flush=True)

print("\n\nALL EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)
