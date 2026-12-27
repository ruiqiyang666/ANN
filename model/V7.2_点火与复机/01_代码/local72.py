from train72 import *
def basis(q,a,use):
    z=np.log1p(q/60)
    f=pd.DataFrame(dict(base=z))
    if use:
        w=a.warm.fillna(0)
        f['n']=a.starts.clip(0,40)/20
        f['warm']=w
        f['step']=a.step.fillna(0)*w
        f['rise']=a.settle.fillna(0)*w
        f['back']=a.rebound.fillna(0)
        f['early']=a.early.fillna(0)
        f['cold']=w*a.log_pause.fillna(0)/7
        f['interaction']=f.n*w
    return f
def corrected(bundle,a,x):
    base,use,cal=bundle
    q,p,_=predict(base,a,x)
    q=60*np.expm1(cal.predict(basis(q,a,use)).clip(0,4.3))
    _,g=m.smooth(x,q)
    ready=q<=150
    hit=np.r_[False,False,ready[2:]&ready[1:-1]&ready[:-2]&(g[2:]==g[:-2])][:len(q)]
    return q,p,m.persist(x,hit,10)
def infer(bundle,a,x):
    return corrected(bundle,a,x) if len(bundle)==3 else predict(bundle,a,x)
if __name__=='__main__':
    ds={c:load(c) for c in v.TRAIN+v.VAL};rs={c:labels(c) for c in ds}
    base=joblib.load(W/'ridge_base.joblib')
    oof=[]
    for c in v.TRAIN:
        tr=[k for k in v.TRAIN if k!=c]
        model=fit(pd.concat([ds[k][0] for k in tr],ignore_index=True),pd.concat([rs[k] for k in tr],ignore_index=True),'ridge_base')
        oof.append(predict(model,*ds[c])[0])
    a=pd.concat([ds[k][0] for k in v.TRAIN],ignore_index=True)
    r=pd.concat([rs[k] for k in v.TRAIN],ignore_index=True)
    y=r.y.values;ok=np.isfinite(y)
    g=r.groupby('cycle_id').age.transform('size').values
    rows=[]
    for use in [False,True]:
        b=basis(np.concatenate(oof),a,use)
        for weight in [1,3,6]:
            name=('local' if use else 'cal')+str(weight)
            w=np.sqrt(3000/g)*np.where(y<=300,weight,1)
            model=base,use,Ridge(alpha=600).fit(b[ok],np.log1p(y[ok]/60),sample_weight=w[ok])
            joblib.dump(model,W/(name+'.joblib'))
            for c in v.VAL:rows.append(dict(key=name,c=c,**stats(rs[c],corrected(model,*ds[c]))))
    h=pd.DataFrame(rows)
    h['loss']=.35*h.mae+.45*h.near+.2*h.end
    h.to_csv(O/'local_validation.csv',index=False)
    scores=h.groupby('key').loss.mean().sort_values();print(scores)
    best=next(k for k in scores.index if k.startswith('local'))
    (W/'local.json').write_text(json.dumps(dict(local=best,matched=best.replace('local','cal'),cal=next(k for k in scores.index if k.startswith('cal')))))

