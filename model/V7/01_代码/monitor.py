"""Post-test V7.1 replay. Require persistent evidence; no update from future outcomes."""
from adapt import *
def persist(x,active_mask,minutes):
    age=x.observed_power_on_h.to_numpy()*60
    reset=np.r_[True,(np.diff(sec(x.timestamp))>60)|(np.diff(x.segment_id)!=0)]
    begin=np.maximum.accumulate(np.where(reset|~active_mask,np.arange(len(x)),0))
    # First true point after a false point is where its interval begins.
    begin=np.minimum(begin+(~active_mask[begin]).astype(int),np.arange(len(x)))
    return active_mask & (age-age[begin]>=minutes-1e-4)
def run71(x,p):
    out=x[['cycle_id','timestamp','segment_id']].copy()
    a=past(x,p,'voltage')
    model=joblib.load(W/'voltage_explore.joblib')
    st,fits=model
    z=norm(a.to_numpy(),st).astype('float64')[:,:-1]
    reg,clf=fits['state']
    v=np.column_stack([60*np.expm1(reg.predict(z).clip(0,4.3)),clf.predict_proba(z)[:,1]])
    f=generate(x,p,'feed')['stabilized']
    for ch,pred,gate in [('voltage',v,0.),('feed',f,.05)]:
        q,score,fire=active(x,pred,ch,gate)
        out[ch+'_work_min']=q;out[ch+'_risk_score']=score
        out[ch+'_watch']=fire
        out[ch+'_confirmed']=persist(x,fire,10) if ch=='voltage' else fire
        out[ch+'_first_alert']=out[ch+'_confirmed']&(out[ch+'_confirmed'].cumsum()==1)
    return out
def evaluate():
    allrows=[];results=[]
    for ch in CH:
        for c in VAL+TEST:
            x,p=files(DATA/c)
            det=run71(x,p)
            r=design([c],ch)[2]
            r['age']=x.gun_min.div(60).fillna(x.observed_power_on_h)
            q=det[ch+'_work_min'].to_numpy();score=det[ch+'_risk_score'].to_numpy()
            # products file read by predictor excludes the final, still unpublished product.
            labels=read(c,'products')
            first_event=labels.loc[labels[ch+'_event'].astype(bool),'start'].min()
            for minutes in [0,5,10,15]:
                fire=persist(x,det[ch+'_watch'].to_numpy(),minutes)
                first=np.flatnonzero(fire)
                ix=first[0] if len(first) else None
                summary=metric(r,q,score,fire)
                summary.update(channel=ch,cycle=c,minutes=minutes,first_event=first_event,alert=r.timestamp.iloc[ix] if ix is not None else None,lead=r.y.iloc[ix] if ix is not None else None,
                   lower_at_alert=r.lower.iloc[ix] if ix is not None else None,first30=np.nanmedian(q[r.age<.5]) if (r.age<.5).any() else None,
                   first_next=r.event.iloc[ix] if ix is not None else None)
                results.append(summary)
            r['channel']=ch;r['forecast_min']=q;r['risk_score']=score;r['confirmed']=det[ch+'_confirmed']
            allrows.append(r)
    pd.concat(allrows,ignore_index=True).to_parquet(O/'v71_points.parquet',index=False)
    res=pd.DataFrame(results);res.to_csv(O/'persistence.csv',index=False,encoding='utf-8-sig')
    print(res[['cycle','channel','minutes','lead','lower_at_alert','recall','fpr']].round(2).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--as-of')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.inputs:
        if not args.out or args.out.exists():raise ValueError('Provide a new CSV path')
        run71(*files(args.inputs,args.as_of)).to_csv(args.out,index=False,encoding='utf-8-sig')
    else:evaluate()

