"""V7 work-clock experiment. Uses published products only; no labels in features."""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier,HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import average_precision_score
SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
sys.path.insert(0,str(ROOT.parent))
from project_paths import MODEL_ROOT
DATA=MODEL_ROOT.parent/'dataset'
W=ROOT/'02_权重'; O=ROOT/'03_评估'
TRAIN=['L000','L001','L002','L003','L004','L005','L006']
VAL=['L008','L009'];TEST=['L012','L014','L018']
CH=['voltage','feed']
torch.set_num_threads(4)
def sec(t):return np.asarray(t,dtype='datetime64[s]').astype('int64')
def read(c,n):return pd.read_parquet(DATA/c/(n+'.parquet')).reset_index(drop=True)
def features(x,p,ch):
    # 5-second publication buffer in addition to availability checks.
    p=p[p.label_valid.eq(1)&p.label_available_at.notna()].copy()
    p['seen']=np.maximum(sec(p.label_available_at),sec(p.end)+5)
    p=p.sort_values('seen')
    t=sec(x.timestamp)
    assert np.all(np.diff(t)>0)
    h=x.hopper_is_2.fillna(-2).to_numpy()+1
    age=x.observed_power_on_h.to_numpy()*60
    # Only past observations. A PLC counter is not available in historical training.
    a=pd.DataFrame(dict(age=age/60,run=np.log1p(x.power_run_elapsed_s/60),
                        start=x.power_run_elapsed_s.lt(300).astype(float),hopper=h,
                        station=x.station_is_2))
    if ch=='voltage':
        for k in ['Voltage','voltage_mean_60s','voltage_std_60s','voltage_mean_300s','voltage_std_300s',
                  'mode_voltage_mean_5m','mode_voltage_delta_ref','mode_voltage_low_share_5m']:
            a[k]=x[k]
        a['short_delta']=x.voltage_mean_60s-x.voltage_mean_300s
    else:
        for k in ['active_feedrate','active_disk','active_factor','active_pressure','active_weight','active_carrier']:
            a[k]=x[k]
        a['rate_dev']=(x.active_feedrate-10.1).abs()
        a['efficiency']=x.active_feedrate/(x.active_disk.abs()+.1)
        for n in [12,60,180]:
            z=x.active_feedrate.groupby(h).rolling(n,min_periods=3)
            for name,vals in [('sd',z.std()),('min',z.min()),('max',z.max())]:
                a[name+str(n)]=vals.droplevel(0).reindex(x.index)
    seq=np.full((len(x),16,6),np.nan,np.float32)
    groups=[(np.arange(len(x)),p)] if ch=='voltage' else [(np.flatnonzero(h==i),p[p.hopper==i]) for i in (1,2)]
    history={}
    for ii,g in groups:
        if not len(ii):continue
        def put(key,z):
            if key not in history:history[key]=np.full(len(x),np.nan)
            history[key][ii]=z
        j=np.searchsorted(g.seen.to_numpy(),t[ii],side='right')
        def at(arr,q=j):
            return np.r_[np.nan,np.asarray(arr,float)][q]
        sig=g.voltage_mean if ch=='voltage' else g.feedrate_mean
        sig=sig.astype(float).reset_index(drop=True)
        margin=sig-51 if ch=='voltage' else 1-(sig-10.1).abs()
        put('last',at(sig));put('margin',at(margin))
        for n in [5,20,60,180]:
            ro=sig.rolling(n,min_periods=max(2,n//5))
            put('mean'+str(n),at(ro.mean()));put('std'+str(n),at(ro.std()))
            put('q10_'+str(n),at(ro.quantile(.1)))
            put('low'+str(n),at((margin<(.8 if ch=='voltage' else .6)).astype(float).rolling(n,min_periods=2).mean()))
        put('rel',at(sig.expanding().quantile(.85)-sig.rolling(10,min_periods=1).mean()))
        put('change',at(sig.rolling(10,min_periods=2).mean()-sig.rolling(50,min_periods=4).mean()))
        put('work_since_last',age[ii]-at(np.interp(g.seen,t,age)))
        for n in [30,120,360]:
            i0=np.searchsorted(g.seen.to_numpy(),t[np.searchsorted(age,age[ii]-n)],side='left')
            cs=np.r_[0,sig.cumsum()]
            put('workmean'+str(n),(cs[j]-cs[i0])/np.where(j>i0,j-i0,np.nan))
        # Last 8 completed products + 8 older snapshots at product lags.
        q=np.maximum(0,j[:,None]-np.array([144,96,64,40,24,16,12,8,7,6,5,4,3,2,1,0]))
        for k,z in enumerate([sig,margin,sig.diff(),sig.rolling(5,min_periods=1).mean(),g.pressure_mean,g.station]):
            seq[ii,:,k]=at(z,q)
    a=pd.concat([a,pd.DataFrame(history)],axis=1)
    return a.replace([np.inf,-np.inf],np.nan),seq

def design(cycles,ch):
    bags=[]
    for c in cycles:
        x=read(c,'X_10s');p=read(c,'products');y=read(c,'y_10s')
        a,s=features(x,p,ch)
        assert x[['cycle_id','segment_id','timestamp']].equals(y[['cycle_id','segment_id','timestamp']])
        r=y[['cycle_id','segment_id','timestamp','product_id']].copy()
        r['age']=x.observed_power_on_h
        r['event']=y[ch+'_event_at'];r['y']=y[ch+'_estimate_min']
        r['alarm']=y[ch+'_within_150'].astype(float)
        r['lower']=y[ch+'_work_lower_min'].fillna(y[ch+'_power_lower_s']/60)
        bags.append((a,s,r))
    return (pd.concat([b[0] for b in bags],ignore_index=True),np.concatenate([b[1] for b in bags]),pd.concat([b[2] for b in bags],ignore_index=True))

def scaling(z):
    a=z.reshape(-1,z.shape[-1])
    center=np.nanmedian(a,axis=0)
    spread=np.nanpercentile(a,90,axis=0)-np.nanpercentile(a,10,axis=0)
    return np.nan_to_num(center),np.where(spread>1e-5,spread,1.)
def norm(z,st):
    a=(z-st[0])/st[1]
    return np.nan_to_num(a,nan=0).clip(-4,4).astype('float32')
def weights(r):
    n=r.groupby('cycle_id').age.transform('size').to_numpy()
    w=(n.mean()/n)**.45
    return w*np.where(r.age<1,1.6,1.)
def column_set(a,ch,view):
    if view=='age':return ['age']
    if view=='lean':
        return (['age','run','voltage_mean_300s','voltage_std_300s','mean5','mean20','mean60','std20','rel','change','workmean120','low20']
        if ch=='voltage' else ['run','active_feedrate','rate_dev','std5','std20','low20','sd12','sd60','margin','min60','max60','change','active_disk','active_weight'])
    return list(a.columns)
def tree(b,ch,kind,view):
    a,s,r=b
    cols=column_set(a,ch,view);z=a[cols].to_numpy();st=scaling(z);z=norm(z,st)
    w=weights(r)
    mask=r.y.notna().to_numpy();m=r.alarm.notna().to_numpy()
    if kind=='ridge':reg,clf=Ridge(600),LogisticRegression(C=.005,max_iter=300)
    elif kind=='extra':
        opts=dict(n_estimators=64,max_depth=8,min_samples_leaf=75,random_state=123,n_jobs=3,max_features=.75)
        reg,clf=ExtraTreesRegressor(**opts),ExtraTreesClassifier(**opts)
    elif kind=='hist':
        opts=dict(max_iter=85,max_leaf_nodes=9,min_samples_leaf=110,l2_regularization=15,learning_rate=.055,early_stopping=False,random_state=123)
        reg,clf=HistGradientBoostingRegressor(**opts),HistGradientBoostingClassifier(**opts)
    reg.fit(z[mask],np.log1p(r.y[mask]/60),sample_weight=w[mask])
    clf.fit(z[m],r.alarm[m],sample_weight=w[m])
    return dict(kind=kind,cols=cols,st=st,reg=reg,clf=clf)
class Net(nn.Module):
    def __init__(self,k,n):
        super().__init__()
        self.k=k;w=16
        self.emb=nn.Linear(6,w)
        if k=='gru':self.seq=nn.GRU(w,w,batch_first=True)
        else:
            self.pos=nn.Parameter(torch.randn(1,16,w)*.05)
            self.seq=nn.TransformerEncoderLayer(w,2,32,.12,batch_first=True,norm_first=True)
        self.tab=nn.Sequential(nn.Linear(n,24),nn.SiLU(),nn.Dropout(.15))
        self.head=nn.Sequential(nn.Linear(w+24,20),nn.SiLU(),nn.Dropout(.1),nn.Linear(20,2))
        self.head[-1].bias.data.copy_(torch.tensor([2.3,-1.7]))
    def forward(self,x,s,valid):
        z=self.emb(s)*valid.unsqueeze(-1)
        if self.k=='gru':
            z=self.seq(z)[0]
        else:
            mask=~valid.clone();mask[:,-1]=False
            z=self.seq(z+self.pos,src_key_padding_mask=mask)
        hist=(z*valid.unsqueeze(-1)).sum(1)/valid.sum(1).clamp_min(1).unsqueeze(-1)
        return self.head(torch.cat([hist,self.tab(x)],1))
def tensors(a,s,sc):
    return [torch.from_numpy(z) for z in [norm(a,sc[0]),norm(s,sc[1]),np.isfinite(s[:,:,0])]]
def neural(b,ch,k,seed,epochs=(5,12,22)):
    torch.manual_seed(seed)
    a,s,r=b;cols=column_set(a,ch,'lean')
    A=a[cols].to_numpy();sc=[scaling(A),scaling(s)]
    X=tensors(A,s,sc);net=Net(k,len(cols))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
    y=torch.tensor(np.log1p(r.y.fillna(r.lower).to_numpy()/60),dtype=torch.float32)
    alarm=torch.tensor(r.alarm.fillna(-1).to_numpy(),dtype=torch.float32)
    exact=torch.tensor(r.y.notna().to_numpy())
    # Adjacency only contributes to the loss; no future event identifier enters X.
    paired=torch.tensor((r.event.eq(r.event.shift())&r.cycle_id.eq(r.cycle_id.shift())&r.timestamp.diff().dt.total_seconds().eq(10)).to_numpy())
    Wt=torch.tensor(weights(r),dtype=torch.float32)
    for ep in range(1,max(epochs)+1):
        net.train()
        # Rotate one in four correlated anchors per epoch.
        order=torch.arange((ep-1)%4,len(r),4)
        for ix in order[torch.randperm(len(order))].split(512):
            ids=torch.cat([ix,(ix-1).clamp_min(0)])
            v=net(*(x[ids] for x in X));u,prev=v.chunk(2)
            err=u[:,0]-y[ix]
            err=torch.where(exact[ix],err,err.clamp_max(0))
            reg=nn.functional.smooth_l1_loss(err,torch.zeros_like(err),beta=.5,reduction='none')
            risk=nn.functional.binary_cross_entropy_with_logits(u[:,1],alarm[ix].clamp_min(0),reduction='none')*(alarm[ix]>=0)
            smooth=(u[:,0]-prev[:,0]-(y[ix]-y[(ix-1).clamp_min(0)])).abs()*paired[ix]
            loss=((reg+.65*risk+.08*smooth)*Wt[ix]).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if ep in epochs:
            yield ep,dict(kind=k,cols=cols,sc=sc,net=net.eval())
def predict(bundle,a,s):
    z=a[bundle['cols']].to_numpy()
    if 'net' in bundle:
        X=tensors(z,s,bundle['sc'])
        with torch.no_grad():
            out=torch.cat([bundle['net'](*(q[i:i+1024] for q in X)) for i in range(0,len(a),1024)])
            log=out[:,0].numpy();p=out[:,1].sigmoid().numpy()
    else:
        z=norm(z,bundle['st']);log=bundle['reg'].predict(z);p=bundle['clf'].predict_proba(z)[:,1]
    return np.expm1(log.clip(0,np.log(81)))*60,p

