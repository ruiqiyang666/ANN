"""Optional trained Ricky model; its calendar target never masquerades as energized life."""
from pathlib import Path
import sys,time
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'revision2'))
from neural_study import load_bundle,preprocess,decode,graph_payload

MODEL_ID='ricky_mlp128'
class RickyInference:
    def __init__(self,folder):
        self.model,self.meta=load_bundle(folder)
        self.key=None;self.cached=None

    def summary(self):
        return dict(id=MODEL_ID,name='Ricky · MLP128',name_en='Ricky · MLP128',
                    features=41,prediction_seconds=10,neural=True,
                    target='calendar_minutes_to_terminal_first_product',
                    capabilities=dict(real_activations=True,remaining_products=True,calendar_time=True,
                                      validation_residual_time_range=True,energized_life=False,
                                      voltage_risk=False,feed_risk=False,pressure_risk=False,product_range=False))

    def predict(self,now,cid,seconds,features):
        i=seconds.timestamp.searchsorted(now,side='right')-1
        if i<0:return self.wait('warming_up','等待历史读数')
        row=seconds.iloc[i];segment=row.segment_id
        if (now-row.timestamp).total_seconds()>=2:return self.wait('waiting_samples','历史数据断档')
        if not np.isfinite(row[['Current','Power']].to_numpy(dtype=float)).all():return self.wait('waiting_samples','等待电流与功率读数')
        if row.Current<=100 or row.Power<=5:return self.wait('unpowered','设备未带电')
        current=features[(features.segment_id==segment)&(features.timestamp<=now)].tail(1)
        if current.empty:
            return self.wait('waiting_origin','新模型等待符合训练口径的加工预测点')
        origin=current.timestamp.iloc[0];key=(cid,str(origin))
        # Sampling origins exist only during the training-defined processing gate.
        # Keep a labelled previous estimate during a continuous energized pause;
        # never turn it into a new inference or carry it across a gap/power stop.
        age=float((now-origin).total_seconds())
        observed=seconds.iloc[seconds.timestamp.searchsorted(origin):i+1]
        continuous=(not observed.empty and observed.timestamp.iloc[0]==origin
                    and observed.segment_id.eq(segment).all()
                    and observed.Current.gt(100).all() and observed.Power.gt(5).all()
                    and observed.timestamp.diff().dropna().eq(pd.Timedelta(seconds=1)).all())
        if not continuous:return self.wait('waiting_origin','等待本次带电过程的有效加工预测点')
        def view(result):
            return dict(result,status='holding' if age>=10 else 'ok',
                        reason='加工采样间歇，保留上次有效预测' if age>=10 else '',
                        prediction_age_seconds=age,prediction_current=age<10)
        if key==self.key:return view(self.cached)
        began=time.perf_counter();meta=self.meta;length=meta['config']['length']
        stamps=pd.date_range(end=origin,periods=length,freq='10s')
        prior=features[(features.segment_id==segment)&(features.timestamp<=origin)].set_index('timestamp').reindex(stamps)
        a,_,_=preprocess(prior,meta['fields'],meta['median'],meta['scale'])
        a[prior.cycle_id.isna().to_numpy()]=0
        with torch.inference_mode():
            raw=self.model(torch.as_tensor(a[None],dtype=torch.float32))
            minutes,pieces,r5,r20=map(float,decode(raw,meta['limit_log'])[0].numpy())
        neural=graph_payload(self.model,a,np.arange(length),MODEL_ID+':'+cid+':'+origin.isoformat())
        neural['input_feature_count']=41
        neural['graph']['layers'][-1]['labels']=['calendar time logit','product count logit','conditional 5-min logit','20-min logit']
        half=meta['interval80_validation_residual_minutes']
        prediction=dict(calendar_hours=minutes/60,calendar_range_hours=[max(0,minutes-half)/60,(minutes+half)/60],
                        remaining_products=pieces,product_range=None,low_voltage_score_5m=r5,low_voltage_score_20m=r20,
                        threshold20=meta['threshold'],interval_kind='validation_residual_80_reference_uncalibrated',
                        model=meta['selected'],origin=origin.isoformat()+'+08:00')
        # Nulls are explicit: these tasks were not trained and cannot borrow company outputs.
        outputs=dict(rul_hours=None,rul_interval_hours=None,rul_pieces=pieces,rul_interval_pieces=None,
                     risk_by_type=dict(voltage=None,feedrate=None,hopper_pressure=None),
                     anomaly_300s_probability=None,predicted_anomaly_eta_s=None,anomaly_type=None,
                     alarm_by_type={},alarm_thresholds={},warning_reasons=[],latency_ms=(time.perf_counter()-began)*1000)
        self.cached=dict(status='ok',model_id=MODEL_ID,timestamp=prediction['origin'],outputs=outputs,ricky=prediction,neural=neural,
                         features=[dict(key=k,value=float(v) if np.isfinite(v) else None,z=float(a[-1,j])) for j,(k,v) in enumerate(zip(meta['fields'],current.iloc[0][meta['fields']]))])
        self.key=key
        return view(self.cached)

    @staticmethod
    def wait(status,reason):
        return dict(status=status,reason=reason,model_id=MODEL_ID,ricky=None,neural=None,outputs=None,features=[])
