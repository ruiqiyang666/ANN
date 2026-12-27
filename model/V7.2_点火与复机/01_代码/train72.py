from signals import *
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
import json
def load(c):
    if c.startswith('L'):
        x,p=inputs(c)
        extra=pd.read_parquet(R/'restart.parquet',filters=[('cycle_id','=',c)]).reset_index(drop=True)
        assert x.timestamp.equals(extra.pop('timestamp')) and x.cycle_id.eq(c).all()
        return pd.concat([m.past(x,p,'voltage'),extra.drop(columns='cycle_id')],axis=1),x
    a=pd.read_parquet(O/(c+'voltage.parquet'))
    x,p=inputs(c)
    assert x.timestamp.equals(a.pop('timestamp'))
    return a,x
def labels(c):
    r=v.design([c],'voltage')[2]
    x,_=inputs(c);r.age=x.gun_min.div(60).fillna(x.observed_power_on_h)
    return r
def fit(a,r,version):
    kind,mode=version.split('_')
    cols=list(a.loc[:,'v':'wear'])
    if mode in ['count','both']:cols+=['starts']
    if mode in ['restart','both']:cols+=list(a.loc[:,'warm':'early'])
    st=v.scaling(a[cols].values);z=v.norm(a[cols].values,st).astype(float)
    y=r.y.values;ok=np.isfinite(y);valid=r.alarm.notna()
    group=r.groupby(['cycle_id','event'],dropna=False).age.transform('size').values
    w=(2000/np.maximum(600,group))**.5
    focus=w*np.where((y>15)&(y<=300),2.,1.)
    if kind=='tree':
        reg=HistGradientBoostingRegressor(max_iter=75,learning_rate=.05,max_leaf_nodes=6,min_samples_leaf=550,l2_regularization=100,early_stopping=False,random_state=72)
    else:reg=Ridge(450 if kind=='ridge' else 2200)
    reg.fit(z[ok],np.log1p(y[ok]/60),sample_weight=focus[ok])
    clf=LogisticRegression(C=.004,max_iter=500).fit(z[valid],r.alarm[valid],sample_weight=w[valid])
    return cols,st,reg,clf
def predict(model,a,x):
    cols,st,reg,clf=model;z=v.norm(a[cols].values,st).astype(float)
    pred=np.column_stack([60*np.expm1(reg.predict(z).clip(0,4.3)),clf.predict_proba(z)[:,1]])
    q,p,fire=m.active(x,pred,'voltage',0.)
    return q,p,m.persist(x,fire,10)
def stats(r,res):
    q,p,fire=res
    d=m.metric(r,q,p,fire)
    idx=np.flatnonzero(fire)
    d.update(first=r.timestamp.iloc[idx[0]] if len(idx) else None,lead=r.y.iloc[idx[0]] if len(idx) else None,
        first30=np.median(q[r.age<.5]) if (r.age<.5).any() else None)
    return d
if __name__=='__main__':
    dev=v.TRAIN+v.VAL
    data={c:load(c) for c in dev};rs={c:labels(c) for c in dev}
    rows=[]
    for omit in v.TRAIN+[None]:
        tr=[c for c in v.TRAIN if c!=omit]
        a=pd.concat([data[c][0] for c in tr],ignore_index=True);r=pd.concat([rs[c] for c in tr],ignore_index=True)
        for kind in ['ridge','strong','tree']:
            for mode in ['base','count','restart','both']:
                key=kind+'_'+mode
                model=fit(a,r,key)
                if not omit:joblib.dump(model,W/(key+'.joblib'))
                for c in ([omit] if omit else v.VAL):
                    res=predict(model,*data[c])
                    rows.append(dict(key=key,c=c,part='cv' if omit else 'val',**stats(rs[c],res)))
    h=pd.DataFrame(rows);h.to_csv(O/'selection.csv',index=False)
    h['loss']=.35*h.mae+.45*h.near+.2*h.end
    summary=h.groupby(['key','part']).loss.mean().unstack()
    summary['score']=.5*(summary.cv+summary.val)
    summary=summary.sort_values('score');print(summary.round(2))
    summary.to_csv(O/'scores.csv')
    best=next(k for k in summary.index if k.endswith('_both'))
    (W/'choice.json').write_text(json.dumps(dict(experiment=best,overall=summary.index[0])))

