from select73 import *
from sklearn.linear_model import LogisticRegression
def train_risk(data,cycles):
    f=pd.concat([data[c][0] for c in cycles],ignore_index=True)
    r=pd.concat([data[c][2] for c in cycles],ignore_index=True)
    mask=r.pre&r.alarm.notna()
    # Equalize class influence gently. Score is for ranking only.
    models={}
    for name,cols in [('health',['v','s','s60','q','drift','drop','range','unstable','low','rate','condition','hot']),
                      ('aged',['v','s','s60','q','drift','drop','range','unstable','low','rate','condition','hot','age'])]:
        a=f.loc[mask,cols].values;st=v.scaling(a)
        z=v.norm(a,st).astype(float)
        target=r.alarm[mask].values
        w=np.where(target==1,3.,1.)
        clf=LogisticRegression(C=.008,max_iter=500).fit(z,target,sample_weight=w)
        models[name]=cols,st,clf
    return models
def risk_outputs(f,models):
    preds=[]
    for cols,st,clf in models.values():
        z=v.norm(f[cols].values,st).astype(float)
        preds.append(clf.predict_proba(z)[:,1])
    return np.mean(preds,axis=0)
def alternatives(f,x,preds,prior,score):
    p=m.smooth(x,score)[0]
    warm=f.hot.values
    age=f.age.values
    early=np.exp(-age/6)
    for k in ['state','usage','ensemble']:
        z=np.asarray(preds[k])
        # lifetime prior applies only while young. A persistent high risk opens the short-horizon branch.
        w=.85*early*(1-np.clip(p/.65,0,1)**2)
        q=w*np.maximum(0,prior-60*age)+(1-w)*z
        for thresh in [.30,.50]:
            conf=np.clip((p-.08)/(thresh-.08),0,1)*(1-.6*warm)
            short=150*np.clip((1-p)/(1-thresh),.05,1.4)
            est=q-conf*np.maximum(q-short,0)
            yield k+'_risk'+str(int(thresh*100)),smooth_q(m.smooth(x,est)[0],x)
def train():
    data={c:dataset(c) for c in v.TRAIN+v.VAL}
    records=[]
    for omit in v.TRAIN+[None]:
        if omit and not data[omit][2].pre.any():continue
        train=[c for c in v.TRAIN if c!=omit]
        models=train_risk(data,train)
        if not omit:joblib.dump(models,weights/'risk.joblib')
        for c in ([omit] if omit else v.VAL):
            f,x,r=data[c];preds=pd.read_parquet(out/(c+'_dev.parquet'))
            risk=risk_outputs(f,models)
            for k,q in alternatives(f,x,preds,preds.prior.iloc[0],risk):
                records.append(dict(key=k,part='cv' if omit else 'val',**metrics(c,r,q,alarm(q,x))))
    h=pd.concat([pd.read_csv(out/'development.csv'),pd.DataFrame(records)],ignore_index=True)
    save(h,'all_development')
    g=h.groupby(['key','part'])[['mae','near','end','early_mae','lower_short','alert_cost','hit','neg_rate']].mean()
    g['loss']=.18*g.mae+.22*g.near+.12*g.end+.10*g.early_mae+.08*g.lower_short+.30*g.alert_cost+200*g.neg_rate
    score=g.loss.unstack();score['combined']=.6*score.cv+.4*score.val
    score=score.sort_values('combined');save(score.reset_index(),'all_rank')
    key=score.index[0];print(score.round(1).head(10));print(h[h.key==key][['c','mae','near','end','early','lead','neg_rate']].round(2))
    lock=json.loads((weights/'locked.json').read_text());lock['first_round']=lock['key'];lock['key']=key
    lock['risk_sha']=hashlib.sha256((weights/'risk.joblib').read_bytes()).hexdigest()
    lock['source_sha']['risk73.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (weights/'final.json').write_text(json.dumps(lock,indent=2))
if __name__=='__main__':train()

