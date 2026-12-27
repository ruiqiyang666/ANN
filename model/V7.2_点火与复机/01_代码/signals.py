from pathlib import Path
import sys, numpy as np,pandas as pd,joblib
R=Path(__file__).resolve().parents[1];O=R/'03_评估';W=R/'02_权重'
sys.path.insert(0,str(R.parent))
from project_paths import paths,MODEL_ROOT
def unique(p,pat):
    a,=[f for f in p.glob(pat) if f.is_dir()]
    return a
old=MODEL_ROOT/'V7'
sys.path.insert(0,str(old/'01_代码'))
import monitor as m,v7 as v
j=paths()['data_root'];pool=unique(j/'04_训练数据','Booth2_末期事件*') if j else None
inc=unique(j/'05_分析与交付','*增量待核对*') if j else None
def raw(c):
    if j is None:raise RuntimeError('Raw PLC audit requires QIANGSHENG_DATA_ROOT. Use replay_v7.py for dataset cycles.')
    cols=['timestamp','Current','Power','Voltage','Station_1','Station_2']
    if c>='L014':cols+=['Ignitions','stream_ok','Gun_Hours']
    if c>='L017':
        s=pd.read_parquet(inc/'observations'/('P18' if c=='L018' else c)/'seconds.parquet',columns=cols)
    else:
        f=paths()['snapshot']/'plc_seconds.parquet' if c>='L014' else pool/'context/seconds.parquet'
        s=pd.read_parquet(f,columns=cols,filters=[('cycle_id','=',c)])
    return s.reset_index(drop=True)
def inputs(c):
    if c.startswith('L'):return m.files(v.DATA/c)
    folder=inc/'observations'/c
    x=pd.read_parquet(folder/'X_all_10s.parquet').reset_index(drop=True)
    p=pd.read_parquet(folder/'products.parquet')
    return x,p[p.label_available_at.le(x.timestamp.max())]
def states(s):
    known=s.Current.notna()&s.Power.notna()
    if 'stream_ok' in s:known &= s.stream_ok.eq(1)
    return np.where(known,(s.Current.gt(100)&s.Power.gt(5)).astype(int),-1)
def runs(s,c=None):
    t=v.sec(s.timestamp);assert np.all(np.diff(t)>0)
    a=states(s);on=a==1
    # Only declare ignition after 3 observed powered seconds. Initial run may be truncated.
    i=np.where(on & np.r_[True,(~on[:-1])|(np.diff(t)>3)])[0]
    end=np.where(on & np.r_[(~on[1:])|(np.diff(t)>3),True])[0]+1
    ok=(end-i>=3)&(t[np.minimum(i+2,len(t)-1)]-t[i]==2);i=i[ok];end=end[ok]
    off=np.where(a==0)[0]
    last=np.searchsorted(off,i)
    valid=(last>=3)&(np.r_[0,off][last]==i-1)&(np.r_[0,off][np.maximum(0,last-2)]==i-3)&(t[i]-t[np.maximum(i-3,0)]==3)
    e=pd.DataFrame(dict(start=s.timestamp.values[i],stop=s.timestamp.values[end-1],seconds=end-i,detected=valid))
    e['observed_n']=valid.cumsum()
    e['pause_s']=(e.start-e.stop.shift()).dt.total_seconds()-1
    missing=np.cumsum((a<0)|np.r_[False,np.diff(t)>3])
    e['uncertain']=np.r_[True,missing[i[1:]]!=missing[end[:-1]-1]] if len(e) else []
    e['gap_s']=e.pause_s.where(~e.uncertain & valid)
    volt=s.Voltage.to_numpy()
    proc=(s.Station_1.abs().gt(50)|s.Station_2.abs().gt(50)).to_numpy()
    for name,l,h in [('v10',0,10),('v60',10,60),('v180',60,180),('v600',180,600),('tail',-120,0)]:
        def med(b,d):
            z=volt[b:d];z=z[np.isfinite(z)]
            return np.median(z) if len(z)>=5 else np.nan
        e[name]=[med(b+l,min(b+h,d)) if l>=0 else med(max(b,d+l),d) for b,d in zip(i,end)]
    e['processing_s']=[proc[b:d].sum() for b,d in zip(i,end)]
    e['previous']=e['tail'].shift().where(~e.uncertain)
    e['change']=e.v60-e.previous
    e['plc']=np.nan;e['offset_s']=np.nan
    if 'Ignitions' in s:
        count=s.Ignitions.where(s.stream_ok.eq(1)).ffill()
        e['plc']=count.to_numpy()[np.minimum(i+10,end-1)]
        rises=np.where(count.diff().gt(0))[0];free=set(rises)
        for k in np.where(valid)[0]:
            h=min(free,key=lambda b:abs(t[b]-t[i[k]]),default=None)
            if h is not None and abs(t[h]-t[i[k]])<=15:
                e.loc[k,'offset_s']=t[i[k]]-t[h];free.remove(h)
        if c:print(c,'counter',count.dropna().iloc[[0,-1]].tolist(),'rises/detected/matched',len(rises),sum(valid),e.offset_s.count(),'unmatched',s.timestamp.iloc[sorted(free)].astype(str).tolist()[:4])
    return e,i,end
def extras(s,x,e,i,end):
    # Never expose retrospective profiles, stop times or future PLC values to regression.
    t=v.sec(s.timestamp);b=np.searchsorted(t,v.sec(x.timestamp),side='right')-1
    k=np.searchsorted(i+2,b,side='right')-1
    z=e.reindex(k).reset_index(drop=True)
    n=z.observed_n.fillna(0).to_numpy()
    if 'Ignitions' in s:
        real=s.Ignitions.where(s.stream_ok.eq(1)).ffill().to_numpy()[b]
        n=np.where(np.isfinite(real),real,n)
    dt=b-i[k]+1
    ok=(k>=0)&(b<end[k])&z.detected.to_numpy(dtype=bool)
    first=z.v60.where(ok & (dt>=60))
    # No carry across missing stream for relative step.
    prev=z.previous.where(ok)
    warm=np.where(ok,np.exp(-dt/600),0.)
    cur=x.voltage_mean_60s
    return pd.DataFrame(dict(starts=n,warm=warm,log_pause=np.log1p(z.gap_s.clip(0,43200)/60),
        initial=first.clip(49,60),step=(first-prev).clip(-4,4),settle=(cur-first).clip(-5,5),
        rebound=(cur-prev).clip(-4,4)*warm,settled=(cur-prev).clip(-4,4),early=warm*(cur-54).clip(-4,4)))
if __name__=='__main__':
    profile=[]
    for c in ['L015','L016','L017']+v.TRAIN+v.VAL+v.TEST+['P20','P21']:
        s=raw(c);e,i,end=runs(s,c);e.insert(0,'cycle',c);profile.append(e)
        if c in ['L015','L016','L017']:continue
        x,p=inputs(c);a=extras(s,x,e,i,end)
        for ch in ['voltage','feed']:
            if ch=='feed' and not (x.hopper_is_2.isin([0,1])).any():continue
            f=m.past(x,p,ch)
            pd.concat([x[['timestamp']],f,a],axis=1).to_parquet(O/(c+ch+'.parquet'),index=False)
    pd.concat(profile).to_csv(O/'runs.csv',encoding='utf-8-sig',index=False)

