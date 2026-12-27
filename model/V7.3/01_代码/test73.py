from risk73 import *
def restore():
    lock=json.loads((weights/'final.json').read_text())
    for file,h in lock['source_sha'].items():assert hashlib.sha256((ROOT/'01_代码'/file).read_bytes()).hexdigest()==h
    for k,name in [('model_sha','ensemble'),('risk_sha','risk')]:
        assert hashlib.sha256((weights/(name+'.joblib')).read_bytes()).hexdigest()==lock[k]
    return lock['key'],joblib.load(weights/'ensemble.joblib'),joblib.load(weights/'risk.joblib')
def infer73(bundle,f,x):
    name,model,clf=bundle
    z=predict_models(model,f);s=risk_outputs(f,clf)
    candidates=alternatives(f,x,z,model[0],s) if 'risk' in name else variants(f,x,z,model[0])
    q=next(q for k,q in candidates if k==name)
    return q,alarm(q,x),s
def prefix(bundle,s,x,p):
    e,i,end=runs(s)
    a=pd.concat([m.past(x,p,'voltage'),extras(s,x,e,i,end)],axis=1)
    return infer73(bundle,features(a,x),x)
def evaluate():
    bundle=restore()
    prior=pd.read_parquet(O/'guarded.parquet')
    base=pd.read_parquet(O/'test.parquet')
    results=[];points=[];timelines=[];decomp=[];summ=[]
    for c in v.TEST+['P20','P21']:
        a,x=load(c);s=raw(c);_,p=inputs(c)
        f=features(a,x)
        res=infer73(bundle,f,x)
        q,hit,risk=res
        for n in [min(6,len(x)),len(x)//3,len(x)//2,len(x)]:
            t=x.timestamp.iloc[n-1]
            z=prefix(bundle,s[s.timestamp<=t],x.iloc[:n],p[p.label_available_at<=t])
            for u,w in zip(res,z):np.testing.assert_allclose(u[:n],w,atol=1e-5)
        assert np.isfinite(q).all()
        timeline=display(s,x,q,hit).assign(c=c);timelines.append(timeline)
        before=prior[prior.cycle_id==c];assert np.array_equal(before.timestamp,x.timestamp)
        if c in v.TEST:
            r=dataset(c)[2]
            for name in ['ridge_base','cal6','local6']:
                z=base[(base.cycle_id==c)&(base.key==name)]
                results.append(dict(version=name,**metrics(c,r,z.forecast_min.values,z.confirmed.values)))
            for name,u,h in [('V7.2',before.forecast_min.values,before.confirmed.values),('V7.3',q,hit)]:
                results.append(dict(version=name,**metrics(c,r,u,h)))
            if c!='L014':
                reg,use,cal=joblib.load(W/'local6.joblib')
                from local72 import basis
                mat=basis(predict(reg,a,x)[0],a,use)*cal.coef_
                for col in mat:decomp.append(dict(c=c,term=col,log_effect=mat.loc[r.new,col].median()))
                decomp.append(dict(c=c,term='intercept',log_effect=cal.intercept_))
        else:r=x[['cycle_id','timestamp','segment_id']].copy();r['age']=f.age
        r['old']=before.forecast_min.values;r['forecast']=q;r['confirmed']=hit;r['score']=risk;r['voltage']=x.Voltage;r['starts']=a.starts
        points.append(r)
        summ.append(dict(c=c,points=len(x),first=q[0],last=q[-1],hold_s=timeline.loc[timeline.state=='hold','seconds'].sum(),alert=x.timestamp[hit].min(),jump_max=np.diff(q).max(),jump_min=np.diff(q).min()))
    h=pd.DataFrame(results);save(h,'cycles');save(pd.DataFrame(decomp),'explain72')
    pts=pd.concat(points,ignore_index=True);pts.to_parquet(out/'points.parquet',index=False)
    save(pd.concat(timelines,ignore_index=True),'display')
    save(pd.DataFrame(summ),'replay')
    rows=[]
    for scope in ['first','all_points']:
        for name,col in [('V7.2','old'),('V7.3','forecast')]:
            r=pts[pts.cycle_id.isin(v.TEST)&pts.y.notna()]
            if scope=='first':r=r[r.pre.eq(True)]
            rows.append(dict(scope=scope,version=name,n=len(r),near_n=r.y.between(120,180).sum(),mae=(r[col]-r.y).abs().mean(),near=(r[col]-r.y).abs()[r.y.between(120,180)].mean(),end=(r[col]-r.y).abs()[r.y<=120].mean()))
    save(pd.DataFrame(rows),'metrics')
    print(pd.DataFrame(rows).round(1));print(h[['version','c','mae','near','end','early','lead','neg_rate','lower_short']].round(2).to_string(index=False))
    print(pd.DataFrame(summ).round(1).to_string(index=False))
if __name__=='__main__':evaluate()

