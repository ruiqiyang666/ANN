from v7 import *
from second import run2
from refine import refine
def smooth(frame,q,window=9):
    # Restart short alarm memory after break; GRU/product history is kept separately.
    t=sec(frame.timestamp)
    br=np.r_[True,(np.diff(t)>60)|(np.diff(frame.segment_id)!=0)|
         (frame.cycle_id.to_numpy()[1:]!=frame.cycle_id.to_numpy()[:-1])]
    group=br.cumsum()
    return pd.Series(q).groupby(group).rolling(window,min_periods=1).median().droplevel(0).to_numpy(),group
def active(frame,pred,channel,gate):
    q,g=smooth(frame,pred[:,0])
    p,_=smooth(frame,pred[:,1])
    ready=(q<=150)&(p>=gate)
    stable=np.r_[False,False,ready[2:]&ready[1:-1]&ready[:-2]&(g[2:]==g[:-2])][:len(ready)]
    return q,p,stable
def assemble(ch,a,raw):
    if ch=='voltage':
        # Replace the short-lived response to a single low product by sustained evidence.
        # A warm restart by itself must not force the clock towards zero.
        v=a.mean20.fillna(a.mean5).fillna(55.).to_numpy()
        slow=np.clip((53.15-v)/.65,0,1)*np.clip(a.age.to_numpy()/3,0,1)
        base,risk=raw['clock80'].T
        vote=np.minimum(raw['linear_focus'][:,0],raw['forest_focus'][:,0])
        # Do not lift a close-to-threshold estimate in a mature, sustained low-voltage regime.
        low=np.minimum(vote,np.maximum(0,(v-51)*90))
        q=base-slow*np.maximum(base-low,0)
        raw['sustained']=np.column_stack((q,np.maximum(risk,slow/(1+np.exp(np.clip((low-150)/60,-20,20))))))
        raw['guarded']=.85*raw['sustained']+.15*raw['ridge_full']
    else:
        raw['blend']=.5*raw['hist_full']+.5*raw['shrink'] if 'hist_full' in raw else raw['shrink']
    return raw
def load_outputs(ch,part):
    raw={k:z for i in ('','2','3') for k,z in np.load(O/f'{ch}_{part}{i}.npz').items()}
    for k in ('gru','trf'):
        for ep in (5,12,22):
            arr=[raw.pop(name) for name in list(raw) if name.startswith(k+'_') and name.endswith('_'+str(ep))]
            if arr:raw[k+str(ep)]=np.median(arr,axis=0)
    a,s,r=design(VAL if part=='validation' else TRAIN,ch)
    assert r.equals(pd.read_parquet(O/f'{ch}_{part}.parquet'))
    raw=assemble(ch,a,raw)
    if part=='oof':raw.pop('blend',None)
    return raw,r
def infer(x,p,ch,name):
    # True gun age, when available, supersedes left-truncated observed age for the physics prior only.
    a,s=features(x,p,ch)
    def treeout(key):
        return np.column_stack(predict(joblib.load(W/f'{ch}_{key}.joblib'),a,s))
    if name[:3] in ('trf','gru'):
        return np.median([treeout(f'{name[:3]}_{seed}_{name[3:]}') for seed in (17,53,89)],axis=0)
    if name.split('_')[0] in ('ridge','extra','hist'):return treeout(name)
    m=joblib.load(W/f'{ch}_round2.joblib')
    alt=a.copy()
    if ch=='voltage':alt['age']=x.gun_min.div(60).fillna(a.age)
    raw=run2(m,alt,ch)
    if name in raw:return raw[name]
    raw.update({k:treeout(k) for k in ['ridge_full','extra_full']})
    if ch=='feed':raw['hist_full']=treeout('hist_full')
    raw.update(refine(joblib.load(W/f'{ch}_round3.joblib'),alt,ch,raw))
    return assemble(ch,alt,raw)[name]
def metric(r,q,p,fire):
    y=r.y.to_numpy();ok=r.alarm.notna().to_numpy();target=r.alarm.to_numpy()
    pos=target==1;neg=target==0
    win=(y>=120)&(y<=180)
    def mean(z):return float(np.nanmean(z)) if np.isfinite(z).any() else np.nan
    def err(mask):return mean(abs(q[mask]-y[mask]))
    age=r.age.to_numpy()
    jump=(np.diff(sec(r.timestamp))==10)&(np.diff(r.segment_id)==0)
    return dict(rows=len(y),exact=int(np.isfinite(y).sum()),mae=err(np.isfinite(y)),medianAE=np.nanmedian(abs(y-q)) if np.isfinite(y).any() else np.nan,
       bias=mean(q-y),near=err(win),end=err(y<=120),logmae=mean(abs(np.log1p(q/60)-np.log1p(y/60))),
       ap=average_precision_score(target[ok],p[ok]) if pos.any() else np.nan,brier=mean((p[ok]-target[ok])**2),
       recall=mean(fire[pos]),fpr=mean(fire[neg]),early_fpr=mean(fire[neg&(age<3)]),jump30=int((np.abs(np.diff(q)[jump])>30).sum()))
def by_cycle(ch,r,z,gate):
    q,p,f=active(r,z,ch,gate)
    details=r.copy();details['forecast_min']=q;details['risk_score']=p;details['confirmed']=f
    summary=[]
    for c,g in details.groupby('cycle_id',sort=False):
        a=g.confirmed
        first=g[a].head(1)
        rec=metric(g,g.forecast_min.to_numpy(),g.risk_score.to_numpy(),a.to_numpy())
        rec.update(cycle=c,first_at=None,lead=np.nan,lower_at_alert=np.nan,first='none',first30=float(g.loc[g.age<.5,'forecast_min'].median()))
        if len(first):
            pt=first.iloc[0]
            verdict=('early_verified' if pt.lower>180 else 'uncertain') if pd.isna(pt.y) else ('early' if pt.y>180 else ('late' if pt.y<120 else 'on_time'))
            rec.update(first_at=str(pt.timestamp),lead=pt.y,lower_at_alert=pt.lower,first=verdict)
        summary.append(rec)
    return pd.DataFrame(summary),details
if __name__=='__main__':
    logs=[]
    for ch in CH:
        for part in ('validation','oof'):
            raw,r=load_outputs(ch,part)
            for name,z in raw.items():
                gate=.15 if ch=='feed' else 0.
                tab,dt=by_cycle(ch,r,z,gate)
                tab['channel']=ch;tab['part']=part;tab['name']=name
                logs.append(tab)
    t=pd.concat(logs)
    t.to_csv(O/'development.csv',index=False,encoding='utf-8-sig')
    print(t[(t.channel=='voltage')&t.name.isin(['sustained','guarded','clock80'])][['part','cycle','name','mae','near','lead','first']].round(1).to_string(index=False))

