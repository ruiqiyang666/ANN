from booth73 import *
def smooth_q(q,x):
    # Limit upward and downward changes by observed work, never wall time.
    dt=np.clip(np.diff(x.observed_power_on_h.values.astype(float))*60,0,1)
    up=np.r_[0,np.cumsum(dt*5)]
    down=np.r_[0,np.cumsum(dt*35)]
    # two-sided recursive limiter, rapid downward correction for a sustained decline
    z=q.copy()
    for k in range(1,len(z)):
        z[k]=max(z[k-1]-(down[k]-down[k-1]),min(z[k],z[k-1]+up[k]-up[k-1]))
    return z
def variants(f,x,preds,prior):
    age=f.age.values
    warm=f.hot.values
    # Moderate the influence of transient low voltage after ignition
    margin=f.condition.fillna(3).values
    damage=np.clip((2.1-margin)/1.65,0,1)*np.clip((f.s.fillna(.2).values-.18)/.22,0,1)
    damage*=1-.65*warm
    clock=np.maximum(prior-age*60,0)
    for name in ['state','usage','restart','ensemble']:
        raw=np.asarray(preds[name])
        for mode in ['raw','prior','wear']:
            q=raw.copy()
            if mode!='raw':
                blend=.85*np.exp(-age/6)*(1-damage)
                q=q*(1-blend)+clock*blend
            if mode=='wear':
                # State evidence can override age, without claiming a fixed death at the population median
                q=(1-damage)*q+damage*np.minimum(q,60+90*np.clip(margin,0,2))
            yield name+'_'+mode,smooth_q(m.smooth(x,q)[0],x)
def alarm(q,x):
    # 10 working minutes evidence, with restart of alert memory at decision gaps
    return m.persist(x,q<=150,10)
def metrics(c,r,q,hit):
    exact=r.pre&r.y.notna();near=exact&r.y.between(120,180);end=exact&(r.y<=120)
    early=r.pre&r.new
    def mean(mask,values):return float(np.mean(np.asarray(values)[mask])) if mask.any() else np.nan
    def mae(mask):return mean(mask,np.abs(q-r.y))
    def med(mask,z):return np.median(np.asarray(z)[mask]) if mask.any() else np.nan
    k=np.flatnonzero(r.pre&hit)
    i=k[0] if len(k) else None
    lead=r.y.iloc[i] if i is not None else np.nan
    return dict(c=c,n=int(exact.sum()),near_n=int(near.sum()),mae=mae(exact),near=mae(near),end=mae(end),
        early=med(early,q),early_target=med(early&exact,r.y),early_mae=mae(early&exact),
        lower_short=mean(r.pre&r.y.isna()&r.lower.notna(),np.maximum(r.lower-q,0)),
        neg_rate=mean(r.pre&r.alarm.eq(0),hit),recall=mean(r.pre&r.alarm.eq(1),hit),
        first=r.timestamp.iloc[i] if i is not None else None,lead=lead,
        first_lower=r.lower.iloc[i] if i is not None else None,
        alert_cost=(min(abs(lead-150),600) if np.isfinite(lead) else 600 if i is not None else 300) if near.any() else np.nan,
        hit=int(120<=lead<=180) if near.any() else np.nan)
def choose():
    rows=[]
    for c in v.TRAIN+v.VAL:
        f,x,r=dataset(c)
        if not r.pre.any():continue
        preds=pd.read_parquet(out/(c+'_dev.parquet'))
        for name,q in variants(f,x,preds,preds.prior.iloc[0]):
            z=metrics(c,r,q,alarm(q,x))
            rows.append(dict(key=name,part='cv' if c in v.TRAIN else 'val',**z))
    h=pd.DataFrame(rows);save(h,'development')
    g=h.groupby(['key','part'])[['mae','near','end','early_mae','lower_short','alert_cost','hit','neg_rate']].mean()
    g['loss']=.18*g.mae+.22*g.near+.12*g.end+.10*g.early_mae+.08*g.lower_short+.30*g.alert_cost+200*g.neg_rate
    save(g.reset_index(),'development_scores')
    score=g.loss.unstack();score['combined']=.6*score.cv+.4*score.val
    score=score.sort_values('combined');save(score.reset_index(),'rank')
    print(score.round(1));key=score.index[0]
    print(h[h.key==key][['c','mae','early','near','end','lead','hit']].round(1))
    lock=dict(key=key,train=v.TRAIN,val=v.VAL,test=v.TEST,model_sha=hashlib.sha256((weights/'ensemble.joblib').read_bytes()).hexdigest(),
              source_sha={k.name:hashlib.sha256(k.read_bytes()).hexdigest() for k in [Path(__file__),ROOT/'01_代码/booth73.py']})
    (weights/'locked.json').write_text(json.dumps(lock,indent=2))
if __name__=='__main__':choose()

