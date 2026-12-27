from v7 import *
from second import aug,run2,second
from sklearn.isotonic import IsotonicRegression
def statefit(a,r,ch):
    # Empirical monotone relation only where sufficient historical products exist.
    if ch=='voltage':
        v=a.mean5.fillna(a.voltage_mean_300s)
        ix=r.y.notna() & v.notna() & (a.age>.5) & (a.run>1.)
        iso=IsotonicRegression(increasing=True,out_of_bounds='clip')
        iso.fit(v[ix],np.log1p(r.y[ix]/60),sample_weight=weights(r)[ix])
        return iso
    # Stable product statistics for feed. Avoid clock-only extrapolation to new hoppers.
    cols=['sd12','sd60','std5','std20','std60','low20','low60','margin','rate_dev','start','run','active_weight','efficiency']
    z=a[cols].to_numpy();st=scaling(z);Z=norm(z,st)
    fit=r.alarm.notna().to_numpy();good=r.y.notna().to_numpy()
    w=weights(r)
    clf=LogisticRegression(C=.002,max_iter=300).fit(Z[fit],r.alarm[fit],sample_weight=w[fit])
    reg=Ridge(700).fit(Z[good],np.log1p(r.y[good]/60),sample_weight=w[good])
    return (cols,st,clf,reg)
def refine(m,a,ch,raw):
    if ch=='voltage':
        v=a.mean5.fillna(a.voltage_mean_300s).fillna(55)
        voltage=np.expm1(m.predict(v))*60
        q,p=raw['clock80'].T
        # At low levels and beyond initial warm-up allow sensor evidence to dominate.
        g=np.clip((53.6-v.to_numpy())/.9,0,1)*np.clip(a.age.to_numpy()/.5,0,1)
        def adapt(base):
            return base-g*np.maximum(0,base-voltage)
        p2=np.maximum(p,g/(1+np.exp((voltage-150)/60)))
        hybrid=adapt(q)
        robust=adapt(.55*q+.45*raw['ridge_full'][:,0])
        return dict(adaptive=np.column_stack([hybrid,p2]),robust=np.column_stack([robust,.7*p2+.3*raw['ridge_full'][:,1]]))
    cols,st,clf,reg=m
    Z=norm(a[cols].to_numpy(),st)
    q=60*np.expm1(reg.predict(Z).clip(0,4))
    p=clf.predict_proba(Z)[:,1]
    return dict(stability=np.column_stack([q,p]),shrink=.4*raw['extra_full']+.3*raw['ridge_full']+.3*np.column_stack([q,p]))
def evalround(ch):
    a,s,r=design(TRAIN,ch);v,_,_=design(VAL,ch)
    for part in ['oof','validation']:
        path=O/(ch+'_'+part)
        raw={**np.load(str(path)+'.npz'),**np.load(str(path)+'2.npz')}
        out={}
        for c in (TRAIN if part=='oof' else [None]):
            mask=r.cycle_id.ne(c) if c else np.ones(len(r),bool)
            m=statefit(a[mask],r[mask],ch)
            if c:
                z=refine(m,a[~mask],ch,{k:q[~mask] for k,q in raw.items()})
                for name,val in z.items():out.setdefault(name,np.zeros((len(r),2)))[~mask]=val
            else:
                joblib.dump(m,W/(ch+'_round3.joblib'))
                out=refine(m,v,ch,raw)
        np.savez_compressed(str(path)+'3.npz',**out)
if __name__=='__main__':
    for ch in CH:evalround(ch)

