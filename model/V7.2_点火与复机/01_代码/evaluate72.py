from local72 import *
def live(s,x,p,model):
    e,i,end=runs(s)
    a=pd.concat([m.past(x,p,'voltage'),extras(s,x,e,i,end)],axis=1)
    return infer(model,a,x)
def display(s,x,q,fire):
    # One gun at a time. Only new valid work anchors may replace the stored value.
    t=v.sec(s.timestamp);b=np.searchsorted(t,v.sec(x.timestamp))
    a=states(s)
    ok=(t[b]==v.sec(x.timestamp))&(a[b]==1)&np.isfinite(q)
    new=np.full(len(s),-1);new[b[ok]]=np.where(ok)[0]
    last=np.maximum.accumulate(new)
    value=np.where((last>=0)&(a>=0),q[last],np.nan)
    status=np.select([a<0,last<0,a==0,new>=0],['unknown','waiting','hold','update'],'powered_wait')
    alarm=(new>=0)&fire[new]
    assert not alarm[a!=1].any()
    off=(status=='hold')
    assert np.all(value[off]==q[last[off]])
    # Compress unchanged states, splitting at all gaps and all updates
    ids=np.where(np.r_[True,(status[1:]!=status[:-1])|(np.diff(t)>1)|(new[1:]>=0)])[0]
    end=np.r_[ids[1:]-1,len(s)-1]
    return pd.DataFrame(dict(start=s.timestamp.values[ids],end=s.timestamp.values[end],state=status[ids],
        work_min=value[ids],new_alarm_state=alarm[ids],seconds=end-ids+1))
def compare():
    choice=json.loads((W/'choice.json').read_text());key=choice['experiment']
    models={k:joblib.load(W/(k+'.joblib')) for k in dict.fromkeys(['ridge_base',choice['overall']]+[key.split('_')[0]+'_'+n for n in ['base','count','restart','both']])}
    local=json.loads((W/"local.json").read_text());key=local["local"]
    for k in local.values():models[k]=joblib.load(W/(k+".joblib"))
    before=pd.read_parquet(old/'03_评估/v71_points.parquet')
    rows=[];points=[];intervals=[];reboots=[]
    for c in v.TEST+['P20','P21']:
        a,x=load(c);s=raw(c);_,p=inputs(c)
        if c in v.TEST:
            r=labels(c)
            z=before[(before.cycle_id==c)&(before.channel=='voltage')]
            assert np.array_equal(z.timestamp.values,r.timestamp.values)
            for name,model in models.items():
                res=infer(model,a,x)
                if name=='ridge_base':np.testing.assert_allclose(res[0],z.forecast_min,atol=1e-3)
                rows.append(dict(c=c,key=name,**stats(r,res)))
                h=r.copy();h['key']=name;h['forecast_min'],h['risk_score'],h['confirmed']=res;points.append(h)
            f=before[(before.cycle_id==c)&(before.channel=='feed')]
            intervals.append(display(s,x,f.forecast_min.values,f.confirmed.values).assign(c=c,channel='feed'))
        q,score,fire=infer(models[key],a,x)
        if c.startswith('P'):
            h=x[['cycle_id','timestamp','segment_id']].copy()
            h['forecast_min']=q;h['confirmed']=fire;h['risk_score']=score
            h['starts']=a.starts;h['V']=x.Voltage;h.to_csv(O/(c+'.csv'),index=False)
        for cut in [max(1,len(x)//3),len(x)]:
            stamp=x.timestamp.iloc[cut-1]
            prefix=live(s[s.timestamp<=stamp],x.iloc[:cut],p[p.label_available_at<=stamp],models[key])
            for actual,ref in zip(prefix,[q,score,fire]):np.testing.assert_allclose(actual,ref[:cut],atol=1e-5)
        timeline=display(s,x,q,fire).assign(c=c,channel='voltage')
        intervals.append(timeline)
        e=pd.read_csv(O/'runs.csv',parse_dates=['start','stop'])
        for u in e[(e.cycle==c)&e.detected].itertuples():
            k=x.timestamp.searchsorted(u.start);l=x.timestamp.searchsorted(u.stop,side='right')
            if not k or k>=l:continue
            t10=x.timestamp.searchsorted(u.start+pd.Timedelta(minutes=10))
            reboots.append(dict(c=c,start=u.start,plc=u.plc,off_s=u.gap_s,before_at=x.timestamp.iloc[k-1],
              before=q[k-1],after_at=x.timestamp.iloc[k],after=q[k],after10=q[t10] if t10<l else np.nan,delta=q[k]-q[k-1],v60=u.v60,v600=u.v600))
    pts=pd.concat(points,ignore_index=True);pts.to_parquet(O/'test.parquet',index=False)
    for name,h in pts.groupby('key'):
        rows.append(dict(c='all',key=name,**m.metric(h,h.forecast_min.values,h.risk_score.values,h.confirmed.values)))
    pd.DataFrame(reboots).to_csv(O/'restarts.csv',index=False)
    pd.concat(intervals,ignore_index=True).to_csv(O/'display.csv',index=False)
    report=pd.DataFrame(rows);report.to_csv(O/'test.csv',index=False)
    print(report[['c','key','mae','near','end','lead','first30','recall','fpr']].round(2).to_string(index=False))
if __name__=='__main__':compare()

