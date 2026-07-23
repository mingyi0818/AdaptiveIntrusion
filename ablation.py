# ablation.py
import os, time, json, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from scipy.stats import f_oneway
import config, data_loader as dl, models as M
import warnings; warnings.filterwarnings('ignore')

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_S = 30000

def te(model, X, y, nc, seed, epochs=25, lr=0.001):
    if len(X)>MAX_S:
        np.random.seed(seed); idx=np.random.choice(len(X),MAX_S,replace=False); X,y=X[idx],y[idx]
    Xtr,ytr,atr,Xva,yva,ava,Xte,yte,ate = dl.split(X,y,seed,config.KN)
    Xt=torch.FloatTensor(Xtr).to(DEV); yt=torch.LongTensor(ytr).to(DEV); at=torch.LongTensor(atr).to(DEV)
    Xv=torch.FloatTensor(Xva).to(DEV); yv=torch.LongTensor(yva).to(DEV); av=torch.LongTensor(ava).to(DEV)
    Xtet=torch.FloatTensor(Xte).to(DEV); atet=torch.LongTensor(ate).to(DEV)
    model=model.to(DEV)
    cc=np.bincount(ytr); cw=1.0/(cc+1e-6); cw=cw/cw.sum()*nc
    ce=nn.CrossEntropyLoss(weight=torch.FloatTensor(cw).to(DEV))
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=config.WD)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=0.5)
    bf,bs=0,None
    for ep in range(epochs):
        model.train(); opt.zero_grad(); lo,_=model(Xt,at); loss=ce(lo,yt); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl,_=model(Xv,av)
        vf=f1_score(yva,vl.argmax(1).cpu().numpy(),average='macro',zero_division=0)
        sch.step(loss.item())
        if vf>bf: bf=vf; bs={k:v.cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(bs); model.to(DEV); model.eval()
    with torch.no_grad(): tl,_=model(Xtet,atet)
    p=tl.argmax(1).cpu().numpy()
    return {'acc':accuracy_score(yte,p),'f1m':f1_score(yte,p,average='macro',zero_division=0),
            'f1mi':f1_score(yte,p,average='micro',zero_division=0),
            'prec':precision_score(yte,p,average='macro',zero_division=0),
            'rec':recall_score(yte,p,average='macro',zero_division=0)}

class NoFS(nn.Module):
    def __init__(s,d,nc,hd=128,nh=4,kn=5,dr=0.3):
        super().__init__(); s.p=nn.Linear(d,hd); s.g1=M.GGNN(hd,nh); s.g2=M.GGNN(hd,nh)
        s.c=nn.Sequential(nn.Linear(hd,hd),nn.ReLU(),nn.Dropout(dr),nn.Linear(hd,nc))
    def forward(s,x,adj): h=F.relu(s.p(x)); h=s.g1(h,adj); h=s.g2(h,adj); return s.c(h),None

class NoGate(nn.Module):
    def __init__(s,d,nc,hd=128,nh=4,kn=5,dr=0.3):
        super().__init__(); s.fg=M.FSGate(d,hd//2); s.p=nn.Linear(d,hd)
        s.nh=nh; s.hd=hd//nh; s.wq=nn.Linear(hd,hd); s.wk=nn.Linear(hd,hd); s.wv=nn.Linear(hd,hd)
        s.nm=nn.LayerNorm(hd); s.c=nn.Sequential(nn.Linear(hd,hd),nn.ReLU(),nn.Dropout(dr),nn.Linear(hd,nc))
    def forward(s,x,adj):
        xs,fw=s.fg(x); h=F.relu(s.p(xs))
        for _ in range(2):
            B,D=h.shape; K=adj.shape[1]; nf=h[adj]
            q=s.wq(h).view(B,s.nh,s.hd).unsqueeze(2)
            k=s.wk(nf).view(B,K,s.nh,s.hd).transpose(1,2)
            v=s.wv(nf).view(B,K,s.nh,s.hd).transpose(1,2)
            a=F.softmax((q@k.transpose(-2,-1))/(s.hd**0.5),dim=-1)
            h=s.nm((a@v).transpose(1,2).reshape(B,D))
        return s.c(h),fw

class OneGNN(nn.Module):
    def __init__(s,d,nc,hd=128,nh=4,kn=5,dr=0.3):
        super().__init__(); s.fg=M.FSGate(d,hd//2); s.p=nn.Linear(d,hd); s.g1=M.GGNN(hd,nh)
        s.c=nn.Sequential(nn.Linear(hd,hd),nn.ReLU(),nn.Dropout(dr),nn.Linear(hd,nc))
    def forward(s,x,adj): xs,fw=s.fg(x); h=F.relu(s.p(xs)); h=s.g1(h,adj); return s.c(h),fw

if __name__=='__main__':
    print("Loading NSL-KDD..."); X,y,nc=dl.load_nsl(); print(f"  {X.shape} {nc}c")

    VARS = {'AFS-GN (Full)': lambda: M.AFSGNet(X.shape[1],nc,config.HD,config.NH,config.KN,config.DROP),
            'w/o Feature Selection': lambda: NoFS(X.shape[1],nc,config.HD,config.NH,config.KN,config.DROP),
            'w/o Gating': lambda: NoGate(X.shape[1],nc,config.HD,config.NH,config.KN,config.DROP),
            'Single GNN Layer': lambda: OneGNN(X.shape[1],nc,config.HD,config.NH,config.KN,config.DROP)}

    raw = []
    for vn,ctor in VARS.items():
        print(f"\n  {vn}")
        for s in config.SEEDS:
            m=ctor(); r=te(m,X,y,nc,s); r['variant']=vn; r['seed']=s; raw.append(r)
            print(f"    s={s}: f1m={r['f1m']:.4f}")

    pd.DataFrame(raw).to_csv(os.path.join(config.TDIR,'ablation_raw.csv'),index=False,float_format='%.6f')

    rows=[]
    for vn in VARS:
        for mk in ['acc','f1m','f1mi','prec','rec']:
            v=[r[mk] for r in raw if r['variant']==vn]
            rows.append({'variant':vn,'metric':mk,'mean':np.mean(v),'std':np.std(v),
                'ci_low':np.mean(v)-1.96*np.std(v)/np.sqrt(len(v)),'ci_high':np.mean(v)+1.96*np.std(v)/np.sqrt(len(v))})
    pd.DataFrame(rows).to_csv(os.path.join(config.TDIR,'ablation_results.csv'),index=False,float_format='%.6f')

    groups={vn:[r['f1m'] for r in raw if r['variant']==vn] for vn in VARS}
    f_st,pv=f_oneway(*groups.values())
    print(f"\n  ANOVA: F={f_st:.4f} p={pv:.6f}")
    pd.DataFrame([{'f_statistic':f_st,'p_value':pv,'df_between':len(groups)-1,'df_within':sum(len(g) for g in groups.values())-len(groups)}]).to_csv(
        os.path.join(config.TDIR,'anova_test.csv'),index=False,float_format='%.6f')

    # sensitivity
    print("\n===== SENSITIVITY =====")
    sens=[]
    ptest={'hidden_dim':[64,96,128,160,192],'num_heads':[1,2,4,8],'k_neighbors':[3,5,7,10,15],'dropout':[0.1,0.2,0.3,0.4,0.5],'lr':[0.0005,0.001,0.002,0.005]}
    defs={'hidden_dim':128,'num_heads':4,'k_neighbors':5,'dropout':0.3,'lr':0.001}
    for pn,pvs in ptest.items():
        bl=None
        for pv in pvs:
            hd=config.HD; nh=config.NH; kn=config.KN; dr=config.DROP
            if pn=='hidden_dim': hd=pv
            elif pn=='num_heads': nh=pv
            elif pn=='k_neighbors': kn=pv
            elif pn=='dropout': dr=pv
            lr=pv if pn=='lr' else 0.001
            m=M.AFSGNet(X.shape[1],nc,hd,nh,kn,dr)
            r=te(m,X,y,nc,42,epochs=25,lr=lr)
            sens.append({'parameter':pn,'value':pv,'acc':r['acc'],'f1_macro':r['f1m']})
            if pv==defs[pn]: bl=r['f1m']
            print(f"  {pn}={pv}: f1m={r['f1m']:.4f}")
        if bl and bl>0:
            for r in sens:
                if r['parameter']==pn and r['value']!=0 and defs[pn]!=0:
                    dp=(r['value']-defs[pn])/defs[pn]; df1=(r['f1_macro']-bl)/bl
                    el=df1/dp if dp!=0 else 0
                    r['elasticity']=el
                    r['sensitivity']='High' if abs(el)>0.5 else 'Medium' if abs(el)>0.2 else 'Low'
    pd.DataFrame(sens).to_csv(os.path.join(config.TDIR,'sensitivity_results.csv'),index=False,float_format='%.6f')

    m=M.AFSGNet(X.shape[1],nc)
    with open(os.path.join(config.TDIR,'model_complexity.json'),'w') as f:
        json.dump({'total_params':sum(p.numel() for p in m.parameters()),'input_dim':int(X.shape[1])},f,indent=2)
    print(f"\nParams: {sum(p.numel() for p in m.parameters())}")