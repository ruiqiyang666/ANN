"""V7.1 exploratory follow-up. No test labels used to fit coefficients or choose configurations."""
from predict7 import *
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import RobustScaler

def windows(x,ch):
    # Aggregate across powered minutes, resampling one median per minute to limit autocorrelation.
    minute=np.floor(x.observed_power_on_h.to_numpy()*60).astype(int)
    result={}
    def add(name,series):
        s=pd.Series(series).groupby(minute).median()
        for window in (5,20,60):
            # Closed minutes only. Gaps with no processing have no artificial zero reading.
            b=s.reindex(range(minute.max()+1)).shift(1).rolling(window,min_periods=2).median()
            result[name+str(window)]=b.to_numpy()[minute]
    if ch=='voltage':
        add('V',x.voltage_mean_300s)
        add('S',x.voltage_std_300s)
        add('inst',x.Voltage)
    else:
        add('error',(x.active_feedrate-10.1).abs())
        add('flow',x.active_feedrate)
        add('disk',x.active_disk)
        add('weight',x.active_weight)
    return pd.DataFrame(result)
def past(x,p,ch):
    a,_=features(x,p,ch)
    roll=windows(x,ch)
    if ch=='voltage':
        vol=roll.V20.fillna(roll.V5).fillna(a.voltage_mean_300s).fillna(55)
        sd=roll.S20.fillna(roll.S5).fillna(a.voltage_std_300s).fillna(.25)
        X=pd.DataFrame(dict(v=vol.clip(51,55),s=sd.clip(.1,.7),v60=roll.V60.clip(51,55),
                   s60=roll.S60.clip(.1,.7),q=a.q10_20.clip(50,55),drift=vol-roll.V60,
                   current=roll.V5.clip(51,55),tail=(vol-2*sd).clip(50,55),
                   low=(53.5-vol).clip(0,2.5),spread=a.std20.clip(0,1)))
        X['wear']=(vol-2*sd)
        X['age']=a.age
    else:
        X=pd.concat([roll,a[['sd60','sd180','std20','std60','low60','efficiency','margin','active_weight','run','hopper']]],axis=1)
        X['change_rate']=roll.flow5-roll.flow60
        X['change_disk']=roll.disk5-roll.disk60
        X['age']=a.age
    return X
def featurize(cycles,ch):
    return pd.concat([past(read(c,'X_10s'),read(c,'products'),ch) for c in cycles],ignore_index=True)
def robust_fit(A,r,ch):
    st=scaling(A.to_numpy())
    z=norm(A.to_numpy(),st).astype('float64')
    obs=r.y.notna().to_numpy();v=r.y.to_numpy()
    m=r.alarm.notna().to_numpy()
    group=r.groupby(['cycle_id','event'],dropna=False).age.transform('size').to_numpy()
    w=(2000/np.maximum(600,group))**.5
    # Increase influence of short lifetimes, cap the influence of consecutive faults.
    focus=w*np.where((v>15)&(v<=300),2.,1.)
    fits={}
    for mode in ('state','usage'):
        u=z[:,:-1] if mode=='state' else z
        reg=Ridge(450).fit(u[obs],np.log1p(v[obs]/60),sample_weight=focus[obs])
        risk=LogisticRegression(C=.004,max_iter=500).fit(u[m],r.alarm[m],sample_weight=w[m])
        fits[mode]=reg,risk
    return st,fits
def transform(b,A,ch,base):
    st,fits=b
    z=norm(A.to_numpy(),st).astype('float64')
    out={}
    for mode,(reg,clf) in fits.items():
        u=z[:,:-1] if mode=='state' else z
        out[mode]=np.column_stack([60*np.expm1(reg.predict(u).clip(0,4.3)),clf.predict_proba(u)[:,1]])
    if ch=='voltage':
        # Distance to failure under persistent decline. Suppress a brief dip with a longer robust median.
        v=A.v.to_numpy();s=A.s.to_numpy()
        prior=base['clock80'][:,0]
        for name,margin in [('narrow',2.),('wide',3.)]:
            deficit=np.clip((51+margin-(v-s))/1.,0,1)*np.clip(A.age.to_numpy()/1.,0,1)
            near=out['state'][:,0]
            q=prior+(np.minimum(prior,near)-prior)*deficit
            out[name]=np.column_stack([q,np.maximum(out['state'][:,1]*deficit,base['clock80'][:,1])])
        # Fallback to a conditional regression when the life prior and physiological wear disagree.
        sw=np.clip((54.5-v)/1.5,0,1)*np.clip(A.age.to_numpy()/1.,0,1)
        regression=.5*out['state']+.5*out['usage']
        out['conditional']=base['clock80']*(1-sw[:,None])+regression*sw[:,None]
        out['ensemble']=.5*out['usage']+.5*base['gru5']
    else:
        out['ensemble']=.5*out['state']+.5*base['stabilized']
    return out

def simulate(ch):
    b,r=get(ch,'oof');zz,v=get(ch,'validation')
    a=featurize(TRAIN,ch);av=featurize(VAL,ch)
    outs={};model=robust_fit(a,r,ch)
    for c in TRAIN:
        m=r.cycle_id.eq(c).to_numpy()
        ref={k:z[m] for k,z in b.items()}
        tmp=transform(robust_fit(a[~m],r[~m],ch),a[m],ch,{**ref,'gru5':ref['ridge_full']})
        for key,z in tmp.items():
            if key=='ensemble' and ch=='voltage':continue
            outs.setdefault(key,np.zeros((len(r),2)))[m]=z
    val=transform(model,av,ch,zz)
    joblib.dump(model,W/(ch+'_explore.joblib'))
    rows=[]
    for part,split,scores in [('loo',r,outs),('validation',v,val)]:
        for name,z in scores.items():
            for gate in ([0.] if ch=='voltage' else [0.,.05,.1]):
                table,dt=by_cycle(ch,split,z,gate)
                table['part']=part;table['name']=name;table['gate']=gate
                rows.append(table)
    df=pd.concat(rows)
    df.to_csv(O/(ch+'_explore_dev.csv'),index=False,encoding='utf-8-sig')
    print(ch,df.groupby(['part','name','gate'])[['mae','near','recall','fpr','ap']].mean().round(3).to_string())
if __name__=='__main__':
    for ch in CH:simulate(ch)

