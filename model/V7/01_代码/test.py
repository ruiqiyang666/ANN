"""Held-out evaluation of locked models. Entries are next-product forecasts."""
from predict7 import *
def scoring():
    cfg=json.loads((W/'selected.json').read_text('utf8'))
    for f,h in cfg['hashes'].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    assert hashlib.sha256((DATA/'SHA256SUMS.txt').read_bytes()).hexdigest()==cfg['dataset_sha256']
    summaries=[];allrows=[];alerts=[];agg=[]
    for ch in CH:
        rframes=[];zs={}
        for c in TEST:
            x,p=files(DATA/c)
            outputs=generate(x,p,ch)
            a,s,r=design([c],ch)
            r['age']=x.gun_min.div(60).fillna(x.observed_power_on_h)
            rframes.append(r)
            for name in cfg[ch]['compare']:
                z=outputs[name] if name in outputs else infer(x,p,ch,name)
                zs.setdefault(name,[]).append(z)
        r=pd.concat(rframes,ignore_index=True)
        for name,arr in zs.items():
            z=np.vstack(arr)
            tab,detail=by_cycle(ch,r,z,cfg[ch]['floor'])
            tab['channel']=ch;tab['name']=name;summaries.append(tab)
            f=detail.confirmed.to_numpy()
            rec=metric(r,detail.forecast_min.to_numpy(),detail.risk_score.to_numpy(),f)
            rec.update(channel=ch,name=name,macro_mae=tab.mae.mean(),window_rows=int(r.y.between(120,180).sum()),macro_near=tab.near.mean())
            agg.append(rec)
            if name==cfg[ch]['model']:
                detail['channel']=ch;allrows.append(detail)
                for cid,b in detail.groupby('cycle_id'):
                    events=read(cid,'products')
                    events=events.loc[events[ch+'_event'].astype(bool)]
                    flags=b.confirmed & ~b.confirmed.shift(1,fill_value=False)
                    for j,t in enumerate(events.start):
                        g=b[b.event==t]
                        eligible=g.y.between(120,180).sum()
                        fired=g.loc[flags.reindex(g.index)]
                        first=fired.iloc[0] if len(fired) else None
                        lead=first.y if first is not None else np.nan
                        verdict=('miss' if first is None else ('on_time' if 120<=lead<=180 else ('early' if lead>180 else 'late')))
                        alerts.append(dict(cycle=cid,channel=ch,event_at=t,first_event=j==0,points=len(g),window_rows=eligible,
                                           first_alert=first.timestamp if first is not None else None,work_lead=lead,verdict=verdict))
    detail=pd.concat(allrows)
    detail.to_parquet(O/'test_predictions.parquet',index=False)
    tab=pd.concat(summaries)
    tab.to_csv(O/'test_cycles.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(alerts).to_csv(O/'test_events.csv',index=False,encoding='utf-8-sig')
    t=pd.DataFrame(agg)
    t.to_csv(O/'test_summary.csv',index=False,encoding='utf-8-sig')
    print(t[['channel','name','mae','macro_mae','near','end','ap','recall','fpr','early_fpr']].round(3).to_string(index=False))
    print(tab[tab.apply(lambda v:cfg[v.channel]['model']==v['name'],axis=1)].round(3).to_string(index=False))
if __name__=='__main__':scoring()

