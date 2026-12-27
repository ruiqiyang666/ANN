from pathlib import Path
import sys,json,hashlib,joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from project_paths import MODEL_ROOT,paths
prev,=MODEL_ROOT.glob('V7.2_点火与复机*')
sys.path.insert(0,str(prev/'01_代码'))
from evaluate72 import *
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge,HuberRegressor
out=ROOT/'03_评估';weights=ROOT/'02_权重'
left=set(pd.read_csv(v.DATA/'cycles.csv').query('left_censored==1').cycle_id)
def features(a,x):
    f=a[['v','s','q','v60','s60','drift','current','spread','wear','tail']].copy()
    age=x.observed_power_on_h if 'gun_min' not in x else x.gun_min.div(60).fillna(x.observed_power_on_h)
    # Past closed powered-minute summaries only
    minute=(60*x.observed_power_on_h).astype(int)
    def hist(z,win,quant):
        h=z.groupby(minute).median().reindex(range(minute.max()+1)).shift()
        return h.rolling(win,min_periods=3).quantile(quant).to_numpy()[minute]
    voltage=x.voltage_mean_60s
    hi=hist(voltage,360,.85)
    f['drop']=(hi-a.v).clip(-1,4)
    f['range']=(hi-hist(voltage,60,.10)).clip(0,5)
    f['unstable']=hist(x.voltage_std_300s,60,.75).clip(0,1)
    f['low']=hist(voltage,30,.15).clip(50,56)
    f['rate']=(a.s-a.s60).clip(-.4,.4)
    f['condition']=(f.v-51-2*f.s).clip(-1,4)
    f['age']=age
    f['hot']=a.warm.fillna(0).clip(0,1)
    f['recover']=a.settle.fillna(0)*f.hot
    f['dip']=a.rebound.fillna(0)
    f['cycles']=a.starts.clip(0,40)
    return f
def dataset(c):
    a,x=load(c);f=features(a,x);r=labels(c)
    p=v.read(c,'products');t=p.loc[p.voltage_event.eq(1),'start'].min()
    r['pre']=r.timestamp.lt(t) if pd.notna(t) else True
    r['new']=(c not in left)&(r.age<=.5)
    assert not (r.pre&r.y.notna()&r.event.ne(t)).any()
    return f,x,r
def training(data,cycles):
    bags=[];lives=[]
    for c in cycles:
        f,x,r=data[c];k=r.pre&r.y.notna()
        if not k.any():continue
        if c not in left:
            # observed time to first event, a lower approximation across missing data
            lives.append(float((r.age[k]*60+r.y[k]).median()))
        bags.append((f[k],r[k]))
    return pd.concat([b[0] for b in bags],ignore_index=True),pd.concat([b[1] for b in bags],ignore_index=True),np.median(lives)
def fit_models(data,cycles):
    f,r,prior=training(data,cycles)
    y=r.y.values
    # cap correlated samples to one per 30s of work, balance guns, mild emphasis near failure
    ids=np.where(~r.assign(bin=np.floor(r.age*120)).duplicated(['cycle_id','bin']))[0]
    groups=r.groupby('cycle_id').age.transform('size').values
    w=np.clip((4000/groups)**.5,.6,1.8)*np.where(y<=300,1.7,1.)
    w=w[ids];w/=w.mean()
    models={}
    for name,cols in [('state',list(f.loc[:,'v':'condition'])),('usage',list(f.loc[:,'v':'age'])),('restart',list(f))]:
        a=f[cols].values[ids];st=v.scaling(a);z=v.norm(a,st).astype(float)
        for alg in ['linear','forest','extra','boost']:
            if alg=='linear':reg=Ridge(260)
            if alg=='forest':reg=RandomForestRegressor(n_estimators=80,max_depth=6,min_samples_leaf=100,max_features=.55,max_samples=.65,n_jobs=3,random_state=73)
            if alg=='extra':reg=ExtraTreesRegressor(n_estimators=100,max_depth=7,min_samples_leaf=90,max_features=.65,n_jobs=3,random_state=173)
            if alg=='boost':reg=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=5,min_samples_leaf=180,learning_rate=.04,l2_regularization=55,early_stopping=False,random_state=273)
            reg.fit(z,np.log1p(y[ids]/60),sample_weight=w)
            models[name+'_'+alg]=(cols,st,reg)
    return prior,models
def predict_models(model,f):
    prior,models=model
    preds={}
    for key,(cols,st,reg) in models.items():
        z=v.norm(f[cols].values,st).astype(float)
        preds[key]=60*np.expm1(reg.predict(z).clip(0,4.3))
    for name in ['state','usage','restart']:
        preds[name]=np.median([z for k,z in preds.items() if k.startswith(name+'_')],axis=0)
    preds['ensemble']=np.median([preds[k] for k in ['state','usage','restart']],axis=0)
    return preds
def save(frame,name):frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
def fit_all():
    data={c:dataset(c) for c in v.TRAIN+v.VAL}
    rows=[]
    for omit in v.TRAIN+[None]:
        train=[k for k in v.TRAIN if k!=omit]
        if omit and not data[omit][2].pre.any():continue
        model=fit_models(data,train)
        if not omit:joblib.dump(model,weights/'ensemble.joblib',compress=3)
        for c in ([omit] if omit else v.VAL):
            print(c,train,model[0],flush=True)
            frame=pd.DataFrame(predict_models(model,data[c][0]))
            frame['prior']=model[0];frame.to_parquet(out/(c+'_dev.parquet'),index=False)
            rows.append(dict(c=c,fit=' '.join(train),prior=model[0],pre=data[c][2].pre.sum(),timed=(data[c][2].pre&data[c][2].y.notna()).sum()))
    save(pd.DataFrame(rows),'folds')
if __name__=='__main__':fit_all()

