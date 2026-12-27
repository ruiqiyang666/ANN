"""Run V7 on an available X history and products. No y or future event fields used."""
from fusion import *
import argparse
def generate(x,p,ch):
    a,s=features(x,p,ch)
    def est(key):
        return np.column_stack(predict(joblib.load(W/f'{ch}_{key}.joblib'),a,s))
    m=joblib.load(W/f'{ch}_round2.joblib')
    alt=a.copy()
    if ch=='voltage':
        # PLC observed gun age replaces time since first observation for the usage model.
        alt['age']=x.gun_min.div(60).fillna(a.age)
    raw=run2(m,alt,ch)
    raw.update({k:est(k) for k in ['ridge_full','extra_full','hist_full']})
    raw.update(refine(joblib.load(W/f'{ch}_round3.joblib'),alt,ch,raw))
    raw=assemble(ch,alt,raw)
    safe_rule(raw,alt,ch)
    raw['stack']=forecast(joblib.load(W/f'{ch}_stack.joblib'),raw,ch)
    return raw
def run(x,p,config):
    out=x[['cycle_id','segment_id','timestamp']].copy()
    if x.cycle_id.nunique()!=1 or set(p.cycle_id)-set(x.cycle_id):raise ValueError("one cycle at a time")
    for ch in CH:
        rule=config[ch]
        pred=generate(x,p,ch)[rule['model']]
        q,score,fire=active(x,pred,ch,rule['floor'])
        out[ch+'_work_min']=q;out[ch+'_risk_score']=score
        out[ch+'_confirmed']=fire;out[ch+'_first_alert']=fire&(fire.cumsum()==1)
    return out
def files(d,asof=None):
    x=pd.read_parquet(d/'X_10s.parquet')
    p=pd.read_parquet(d/'products.parquet',columns=['cycle_id','label_available_at','label_valid','end','hopper','pressure_mean','voltage_mean','feedrate_mean','station'])
    if asof is not None:x=x.loc[x.timestamp<=pd.Timestamp(asof)].reset_index(drop=True)
    if x.empty:raise ValueError('no anchors')
    cut=x.timestamp.iloc[-1]
    p=p[p.label_available_at.le(cut)&(p.end+pd.Timedelta(seconds=5)).le(cut)]
    return x,p
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--as-of')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    t=run(*files(args.inputs,args.as_of),json.loads((W/'selected.json').read_text('utf8')))
    t.to_csv(args.out,index=False,encoding='utf-8-sig')
    print(t.tail(1).to_string(index=False))

