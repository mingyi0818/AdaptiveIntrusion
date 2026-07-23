# run_sensitivity.py
import os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
import config, data_loader as dl, models as M
import warnings; warnings.filterwarnings('ignore')

DEV = torch.device('cuda')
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
    bf,bs=0,None
    for ep in range(epochs):
        model.train(); opt.zero_grad(); lo,_=model(Xt,at); loss=ce(lo,yt); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl,_=model(Xv,av)
        vf=f1_score(yva,vl.argmax(1).cpu().numpy(),average='macro',zero_division=0)
        if vf>bf: bf=vf; bs={k:v.cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(bs); model.to(DEV); model.eval()
    with torch.no_grad(): tl,_=model(Xtet,atet)
    p=tl.argmax(1).cpu().numpy()
    return {'acc': accuracy_score(yte,p), 'f1m': f1_score(yte,p,average='macro',zero_division=0)}

X,y,nc=dl.load_nsl()
sens=[]
ptest={'hidden_dim':[64,96,128,160,192],'num_heads':[1,2,4,8],'k_neighbors':[3,5,7,10,15],'dropout':[0.1,0.2,0.3,0.4,0.5],'lr':[0.0005,0.001,0.002,0.005]}
defs={'hidden_dim':128,'num_heads':4,'k_neighbors':5,'dropout':0.3,'lr':0.001}
for pn,pvs in ptest.items():
    bl=None
    for pv in pvs:
        hd,nh,kn,dr=config.HD,config.NH,config.KN,config.DROP
        if pn=='hidden_dim': hd=pv
        elif pn=='num_heads': nh=pv
        elif pn=='k_neighbors': kn=pv
        elif pn=='dropout': dr=pv
        lr=pv if pn=='lr' else 0.001
        m=M.AFSGNet(X.shape[1],nc,hd,nh,kn,dr)
        r=te(m,X,y,nc,42,epochs=25,lr=lr)
        f1m_val = r['f1m']
        sens.append({'parameter':pn,'value':pv,'acc':r['acc'],'f1_macro':f1m_val})
        if pv==defs[pn]: bl=f1m_val
        print(f'{pn}={pv}: f1m={f1m_val:.4f}')
    if bl and bl>0:
        for r in sens:
            if r['parameter']==pn and r['value']!=0 and defs[pn]!=0:
                dp=(r['value']-defs[pn])/defs[pn]; df1=(r['f1_macro']-bl)/bl
                el=df1/dp if dp!=0 else 0
                r['elasticity']=el
                r['sensitivity']='High' if abs(el)>0.5 else 'Medium' if abs(el)>0.2 else 'Low'
pd.DataFrame(sens).to_csv(os.path.join(config.TDIR,'sensitivity_results.csv'),index=False,float_format='%.6f')
print('Sensitivity saved.')