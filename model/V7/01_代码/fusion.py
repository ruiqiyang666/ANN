from policy import *
def inputs(raw,ch):
    keys=['ridge_full','extra_full','linear_focus','forest_focus','risk_curve']
    if ch=='voltage':keys+=['clock80','sustained']
    else:keys+=['stability','shrink']
    return np.column_stack([np.log1p(raw[k][:,0]/60) for k in keys]+[raw[k][:,1] for k in keys])
def fit(raw,r,ch):
    A=inputs(raw,ch); w=weights(r)
    flag=r.y.notna();ok=r.alarm.notna()
    # Nonnegative duration weights on out-of-cycle regression predictions.
    y=np.log1p(r.y[flag]/60)
    z=A[:,:A.shape[1]//2]
    reg=Ridge(1500,positive=True).fit(z[flag],y,sample_weight=w[flag])
    cls=LogisticRegression(C=.003,max_iter=300).fit(A[ok],r.alarm[ok],sample_weight=w[ok])
    return reg,cls
def forecast(model,raw,ch):
    reg,cls=model;A=inputs(raw,ch)
    q=np.expm1(reg.predict(A[:,:A.shape[1]//2]).clip(0,4.35))*60
    p=cls.predict_proba(A)[:,1]
    return np.column_stack([q,p])
def safe_rule(raw,a,channel):
    if channel=='voltage':
        # Restrict calendar-independent life prior to periods without sustained low-voltage evidence.
        z=raw['sustained'].copy()
        marginal=a.mean20.fillna(a.mean5).fillna(a.voltage_mean_300s).fillna(55).to_numpy()
        # Blend a learned clock with short history experts under persistent low readings.
        wt=np.clip((54.1-marginal)/1.4,0,1)*np.clip(a.age.to_numpy()/1.,0,1)
        # Keep applied prior if the model already indicates near failure.
        sensor=np.minimum(raw['ridge_full'][:,0],raw['linear_focus'][:,0])
        z[:,0]-=wt*np.maximum(z[:,0]-sensor,0.)
        z[:,1]=np.maximum(z[:,1],wt*raw['linear_focus'][:,1])
        raw['hybrid']=z
    else:
        raw['blend']=.5*raw['hist_full']+.5*raw['shrink']
        raw['stabilized']=.5*raw['hist_full']+.25*raw['ridge_full']+.25*raw['linear_focus']
def get(ch,part):
    raw,r=load_outputs(ch,part)
    if part=='oof':
        raw.update(dict(np.load(O/f'{ch}_oof4.npz')))
    a=design(VAL if part=='validation' else TRAIN,ch)[0]
    safe_rule(raw,a,ch)
    return raw,r
if __name__=='__main__':
    logs=[]
    for ch in CH:
        tr,r=get(ch,'oof');val,v=get(ch,'validation')
        model=fit(tr,r,ch);joblib.dump(model,W/f'{ch}_stack.joblib')
        val['stack']=forecast(model,val,ch)
        for part,raw,data in [('oof',tr,r),('validation',val,v)]:
            for name,z in raw.items():
                gate=.15 if ch=='feed' else 0.
                tab,dt=by_cycle(ch,data,z,gate)
                tab['channel']=ch;tab['part']=part;tab['name']=name
                logs.append(tab)
    t=pd.concat(logs)
    t.to_csv(O/'selection.csv',index=False,encoding='utf-8-sig')
    print(t[t.name.isin(['hybrid','stabilized','stack','hist_full'])].groupby(['channel','part','name'])[['mae','near','ap','fpr','recall']].mean().round(3))

