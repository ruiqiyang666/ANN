from evaluate72 import *
def guard(x,res,rate):
    raw,p,_=res;q=raw.copy()
    age=x.observed_power_on_h.to_numpy()*60
    # Limit upward revisions, allow immediate deterioration. A new gun starts with empty memory.
    for i in range(1,len(q)):
        dt=max(0.,min(1.,age[i]-age[i-1]))
        q[i]=min(q[i],q[i-1]+rate*dt)
    _,g=m.smooth(x,q)
    ready=q<=150
    hit=np.r_[False,False,ready[2:]&ready[1:-1]&ready[:-2]&(g[2:]==g[:-2])][:len(q)]
    return q,p,m.persist(x,hit,10)
def run():
    model=joblib.load(W/(json.loads((W/'local.json').read_text())['local']+'.joblib'))
    records=[];times=[];points=[];changes=[]
    for c in v.VAL+v.TEST+['P20','P21']:
        a,x=load(c);s=raw(c);_,p=inputs(c)
        rawres=infer(model,a,x)
        if c in v.VAL:
            for rate in [5,10,15]:
                records.append(dict(c=c,rate=rate,**stats(labels(c),guard(x,rawres,rate))))
            if c==v.VAL[-1]:
                d=pd.DataFrame(records);d['loss']=.35*d.mae+.45*d.near+.2*d.end
                rate=int(d.groupby('rate').loss.mean().idxmin())
                (W/'limit.json').write_text(json.dumps(dict(up_per_min=rate)))
            continue
        res=guard(x,rawres,rate);q,score,fire=res
        cut=len(x)//2
        stamp=x.timestamp.iloc[cut-1]
        u=guard(x.iloc[:cut],live(s[s.timestamp<=stamp],x.iloc[:cut],p[p.label_available_at<=stamp],model),rate)
        for actual,ref in zip(u,res):np.testing.assert_allclose(actual,ref[:cut],atol=1e-5)
        if c in v.TEST:
            r=labels(c);records.append(dict(c=c,rate=rate,**stats(r,res)))
        else:r=x[['timestamp','cycle_id','segment_id']].copy()
        r['forecast_min']=q;r['risk_score']=score;r['confirmed']=fire;r['unlimited']=rawres[0]
        r['starts']=a.starts;r['V']=x.Voltage;points.append(r)
        times.append(display(s,x,q,fire).assign(c=c,channel='voltage'))
        if c in v.TEST:
            f=pd.read_parquet(old/'03_评估/v71_points.parquet')
            f=f[(f.cycle_id==c)&(f.channel=='feed')]
            times.append(display(s,x,f.forecast_min.values,f.confirmed.values).assign(c=c,channel='feed'))
        if c=='P20':
            z=x[x.active_feedrate.notna()].reset_index(drop=True)
            fq,fp,ff=m.active(z,m.generate(z,p,'feed')['stabilized'],'feed',.05)
            times.append(display(s,z,fq,ff).assign(c=c,channel='feed'))
        e=pd.read_csv(O/'runs.csv',parse_dates=['start','stop'])
        for b in e[(e.cycle==c)&e.detected].itertuples():
            k=x.timestamp.searchsorted(b.start);l=x.timestamp.searchsorted(b.stop,side='right')
            if not k or k>=l:continue
            t10=x.timestamp.searchsorted(b.start+pd.Timedelta(minutes=10))
            changes.append(dict(c=c,start=b.start,plc=b.plc,off_s=b.gap_s,before_at=x.timestamp.iloc[k-1],before=q[k-1],after_at=x.timestamp.iloc[k],after=q[k],after10=q[t10] if t10<l else np.nan,delta=q[k]-q[k-1],raw_delta=rawres[0][k]-rawres[0][k-1],v60=b.v60,v600=b.v600))
    pts=pd.concat(points,ignore_index=True);pts.to_parquet(O/'guarded.parquet',index=False)
    u=pts[pts.cycle_id.isin(v.TEST)]
    records.append(dict(c='all',rate=rate,**m.metric(u,u.forecast_min.values,u.risk_score.values,u.confirmed.values)))
    h=pd.DataFrame(records);h.to_csv(O/'guard_metrics.csv',index=False)
    print(h[['c','rate','mae','near','end','lead','recall','fpr']].round(3))
    pd.concat(times,ignore_index=True).to_csv(O/'guard_display.csv',index=False)
    z=pd.DataFrame(changes);z.to_csv(O/'guard_restarts.csv',index=False)
    print(z.groupby('c').delta.agg(['min','max','median']).round(2));print(z.tail(1).round(1).to_string(index=False))
if __name__=='__main__':run()

