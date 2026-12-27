from v7 import *
from sklearn.ensemble import RandomForestRegressor
def aug(a,ch):
    if ch=='voltage':
        return pd.DataFrame(dict(hours=a.age,remaining_margin=(a.mean20-51).clip(-1,5),short=(a.mean5-51).clip(-1,5),
                                 recent=a.voltage_mean_300s.clip(50,56),volatility=a.std20,relative=a.rel,drop=a.change,
                                 falling=a.mean20-a.workmean120,low=a.low20,ref=a.mode_voltage_delta_ref,run=a.run))
    return pd.DataFrame(dict(age=a.age,start=a.start,run=a.run,disk=a.active_disk,
                     mass=a.active_weight,pressure=a.active_pressure,eff=a.efficiency,
                     deviation=a.rate_dev,spread=a.sd60,spread_prod=a.std20,
                     unstable=a.low20,offset=(a.mean20-10.1).abs(),recent=a.sd12,hopper=a.hopper))
def level(cycles,ch):
    totals=[]
    for c in cycles:
        if c=='L000' and ch=='voltage':continue # left-truncated
        p=read(c,'products');x=read(c,'X_10s')
        seen=p.start[p[ch+'_event']]
        if not seen.empty:
            totals.append(np.interp(sec(seen.iloc[0]),sec(x.timestamp),x.observed_power_on_h)*60)
    return float(np.median(totals))
def second(a,r,ch,cycles):
    A=aug(a,ch).to_numpy()
    st=scaling(A);Z=norm(A,st)
    exact=r.y.notna().to_numpy();target=r.y.to_numpy()
    alarm=r.alarm.notna().to_numpy()
    # Equalize total influence of distinct observed events with partial shrinkage.
    count=r.groupby(['cycle_id','event'],dropna=False).age.transform('size').to_numpy()
    w=(np.median(count)/np.maximum(count,200))**.45
    w*=np.where(r.age<1,1.5,1.)
    focus=w[exact]*np.where(target[exact]<=240,2.,1.)
    cls=LogisticRegression(C=.003,max_iter=400).fit(Z[alarm],r.alarm[alarm],sample_weight=w[alarm])
    reg=Ridge(300).fit(Z[exact],np.log1p(target[exact]/60),sample_weight=focus)
    # Conditional duration model trained on anchors with an observed endpoint.
    et=ExtraTreesRegressor(n_estimators=60,min_samples_leaf=80,max_depth=7,max_features=.8,random_state=504,n_jobs=3)
    et.fit(Z[exact],np.log1p(target[exact]/60),sample_weight=focus)
    # Classifiers for fixed future horizons also learn from verified non-event stretches.
    heads=[]
    for t in [30,60,90,120,150,180,240,360,480,720,1080,1440]:
        use=exact|(r.lower>t).to_numpy()
        y=(target<=t).astype(float)
        if t==150:use=alarm;y=r.alarm.to_numpy()
        head=LogisticRegression(C=.003,max_iter=300).fit(Z[use],y[use],sample_weight=w[use])
        heads.append(head)
    return dict(reg=reg,cls=cls,et=et,st=st,life=level(cycles,ch),heads=heads)
def run2(m,a,ch):
    Z=norm(aug(a,ch).to_numpy(),m['st'])
    v=np.expm1(m['reg'].predict(Z).clip(0,4.4))*60
    e=np.expm1(m['et'].predict(Z).clip(0,4.4))*60
    p=m['cls'].predict_proba(Z)[:,1]
    H=np.maximum.accumulate(np.stack([f.predict_proba(Z)[:,1] for f in m['heads']],axis=1),axis=1)
    rmst=np.sum((1-H)*np.diff([0,30,60,90,120,150,180,240,360,480,720,1080,1440]),axis=1)
    out=dict(linear_focus=(v,p),forest_focus=(e,p),risk_curve=(rmst,H[:,4]))
    if ch=='voltage':
        # Soft residual lifetime prior. Revert to sensor estimates when nominal life has elapsed.
        prior=m['life']-60*a.age.to_numpy()
        for alpha in [.5,.8]:
            mix=alpha*np.clip((prior+180)/180,0,1)
            smooth=(1-mix)*(.5*v+.5*e)+mix*np.maximum(30,prior)
            risk=.55*p+.45/(1+np.exp(np.clip((smooth-150)/60,-20,20)))
            out['clock'+str(int(alpha*100))]=(smooth,risk)
        # Accelerate only for sustained low, falling voltage. Not a hard limit on a single reading.
        signal=a.mean5.fillna(a.voltage_mean_300s).fillna(55).to_numpy()
        slope=a.change.fillna(0).to_numpy()
        cap=np.maximum(0,(signal-51)*100)
        strength=np.clip((54-signal)/1.5,0,1)*np.clip((.2-slope)/.6,0,1)
        q=out['clock80'][0]
        z=q-strength*np.maximum(q-cap,0)
        out['wear']=(z,.5*p+.5/(1+np.exp(np.clip((z-150)/60,-20,20))))
    return {k:np.column_stack(z) for k,z in out.items()}
if __name__=='__main__':
    for ch in CH:
        a,s,r=design(TRAIN,ch);v,_,_=design(VAL,ch)
        out={}
        for c in TRAIN+[None]:
            flag=r.cycle_id.ne(c) if c else np.ones(len(r),bool)
            m=second(a[flag],r[flag],ch,[q for q in TRAIN if q!=c])
            res=run2(m,a[~flag] if c else v,ch)
            if c:
                for k,z in res.items():out.setdefault(k,np.zeros((len(r),2)))[~flag]=z
            else:
                print(ch,m['life'],flush=True)
                joblib.dump(m,W/(ch+'_round2.joblib'))
                np.savez_compressed(O/(ch+'_validation2.npz'),**res)
        np.savez_compressed(O/(ch+'_oof2.npz'),**out)

