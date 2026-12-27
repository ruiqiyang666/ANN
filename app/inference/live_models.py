"""New-data inference using final weights, never the held-out replay ledger.

The live origin gate is causal (one station and hopper, powered, 3 s confirmation).
Offline full-product eligibility cannot be known during a product; outputs are experimental.
Gun identity isolates history; missing identity disables cycle-dependent models.
"""
import json, logging
from pathlib import Path
import numpy as np
import pandas as pd
from domain.real_contract import REAL_KEYS
from inference.live_features import cycle_features, raw_channels
from inference.electrode import FIELDS, VALUE_FIELDS, VALUE_LABEL, VALUE_UNIT, TARGETS, TARGET_LABEL, raw_values, encode, gru_forward, replay_alarms
from inference.life import run_cycle
from inference import survival as sv
from inference.live_neural import electrode_payload,life_payload,gru_payload

LOG=logging.getLogger(__name__)
MIN_ORIGINS=180

def empty(reason,status='warming_up',needed=None):
    return dict(status=status,reason=reason,needed=needed,outputs=None,neural=None)

def origin_row(frame):
    """Exact frozen raw-input contract: last reading and last 60 rows, ddof=1."""
    q=frame.tail(60)
    result={'timestamp':pd.Timestamp(q.timestamp.iloc[-1]).isoformat()}
    for key in REAL_KEYS:
        result[key+'_last']=float(q[key].iloc[-1]);result[key+'_mean60s']=float(q[key].mean())
    result['Voltage_std60s']=float(q.Voltage.std(ddof=1))
    return result

class LiveModels:
    def __init__(self,service,path):
        self.service=service;self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.gun=None;self.confirmed=False;self.origins=[];self.last=None;self.product_start=None
        self.results={};self._curves={};self._last_save=None;self.gun_since=None
        self.versions={key:obj.version for key,obj in [('electrode',service.electrode),('life',service.life),('survival',service.survival)] if obj is not None}
        if self.path.exists():
            data=json.loads(self.path.read_text(encoding='utf-8'))
            if data.get('contract')==2 and data.get('versions')==self.versions:
                self.gun=data['gun'];self.confirmed=data['confirmed'];self.origins=data['origins']
                self.last=data['last'];self._curves=data.get('curves',{})
                self.gun_since=data.get('gun_since')

    def ids(self):
        return (['electrode'] if self.service.electrode else [])+(['life'] if self.service.life else [])+list(self.service.survival.models if self.service.survival else [])

    def save(self):
        # JSON null is used for missing features; pandas restores it as NaN.
        value=dict(contract=2,versions=self.versions,gun=self.gun,confirmed=self.confirmed,origins=self.origins,last=self.last,curves=self._curves,gun_since=self.gun_since)
        text=json.dumps(value,allow_nan=True)
        value=json.loads(text,parse_constant=lambda _:None)
        temporary=self.path.with_suffix('.partial');temporary.write_text(json.dumps(value,allow_nan=False),encoding='utf-8');temporary.replace(self.path)

    def consume(self,frame,gun,confirmed=False,score=True):
        if not gun:
            self.product_start=None;self.results={}
            return {k:empty('等待有效喷枪编号','waiting_cycle') for k in self.ids()}
        if frame.empty: return {k:empty('等待连续采样') for k in self.ids()}
        row=frame.iloc[-1];stamp=int(pd.Timestamp(row.timestamp).timestamp())
        if gun!=self.gun:
            self.gun=gun;self.confirmed=bool(confirmed);self.origins=[];self.last=None;self.results={};self._curves={};self.product_start=None;self.gun_since=stamp;self._last_save=None
            self.save()
        if self.gun_since is not None:
            frame=frame.loc[frame.timestamp.astype('int64')//10**9>=self.gun_since]
        gate=['Current','Power','Station_1','Station_2','Feedrate_1','Feedrate_2']
        if not np.isfinite(row[gate].to_numpy(dtype=float)).all():
            self.product_start=None;self.results={}
            return {k:empty('加工状态参数质量不足','waiting_samples') for k in self.ids()}
        station=(row.Station_1>50) ^ (row.Station_2>50)
        hopper=(row.Feedrate_1>0) ^ (row.Feedrate_2>0)
        active=bool(row.Current>100 and row.Power>5 and station and hopper)
        if not active:
            self.product_start=None;self.results={}
            return {k:empty('当前不在确认加工时段','idle') for k in self.ids()}
        if self.product_start is None:self.product_start=stamp
        if len(frame)<60 or stamp-self.product_start<3 or stamp%10:
            return self.results or {k:empty('等待 60 秒窗口与 10 秒加工原点') for k in self.ids()}
        window=frame.tail(60)
        if not np.all(np.diff(window.timestamp.astype('int64'))==10**9):
            self.results={}
            return {k:empty('采样中断，等待连续窗口') for k in self.ids()}
        if self.last==stamp:return self.results
        if self.last is not None and stamp<self.last:return self.results
        self.origins.append(origin_row(window));self.last=stamp
        if score:self.evaluate()
        if score and (self._last_save is None or stamp-self._last_save>=60):self.save();self._last_save=stamp
        return self.results

    def evaluate(self):
        q=pd.DataFrame(self.origins)
        if q.empty:return
        q['timestamp']=pd.to_datetime(q.timestamp)
        times=q.timestamp.astype('int64').to_numpy()//10**9;n=len(q);cycles=np.zeros(n,dtype=int);stamp=int(times[-1])
        feat=cycle_features(q);channels=raw_channels(feat).to_numpy(dtype=np.float32)
        common=dict(data_source='kepware_live',held_out=False,cycle_id=self.gun,cycle_start_confirmed=self.confirmed,
                    origin=pd.Timestamp(stamp,unit='s',tz='UTC').isoformat(),origin_age_s=0,age_hours=(n-1)*10/3600,
                    eligibility='causal_processing_gate',experimental=True)
        def policy(scores,threshold,settings):
            e,a,c,last=replay_alarms(times,np.asarray(scores),cycles,threshold,settings)
            return dict(score=float(scores[-1]),threshold=float(threshold),above=bool(scores[-1]>=threshold),
                alarm_active=bool(a[-1]),alarm_emitted=bool(e[-1]),confirmations=int(c[-1]),confirm_needed=int(settings['confirm_origins']),
                alarm_at=pd.Timestamp(int(last[-1]),unit='s',tz='UTC').isoformat() if last[-1]>=0 else None,
                alarm_age_s=int(stamp-last[-1]) if last[-1]>=0 else None)
        def life_result(key,bundle,quantiles,horizons,curve,scores,threshold,settings,z,x,features):
            pair=quantiles[-1];rate=bundle.rate
            output=dict(common,**policy(scores,threshold,settings),status='ok',reason='',model_id=key,model_version=bundle.version,
                rul_hours=float(pair[1]),rul_interval_hours=[float(pair[0]),float(pair[2])],rul_pieces=int(pair[1]*rate),
                rul_interval_pieces=[int(pair[0]*rate),int(pair[2]*rate)],age_pieces=int(common['age_hours']*rate),
                horizons=[dict(hours=h,probability=float(p)) for h,p in zip((1,4,8),horizons[-1])],curve=curve[-1].tolist(),
                inputs=[dict(key=features[i],value=float(x[-1,i]) if np.isfinite(x[-1,i]) else None,z=float(z[-1,i])) for i in np.argsort(-np.abs(z[-1]))[:6]])
            self.results[key]=dict(status='ok',reason='',timestamp=common['origin'],life=output,outputs=None,neural=None)
        electrode=self.service.electrode
        if electrode:
            values=raw_values(np.column_stack([q[k+'_last'] for k in FIELDS]+[q.Voltage_mean60s,q.Voltage_std60s]))
            # Cache scores; only new causal origins are evaluated.
            scores=self._curves.setdefault('electrode_scores',[])
            heads=None;encoded=None
            for i in range(len(scores),n):
                encoded=encode(times,values,cycles,[i],electrode.pre);heads,hidden=gru_forward(electrode.weights,encoded);scores.append(float(heads[0,electrode.head_index]))
            if heads is None:encoded=encode(times,values,cycles,[n-1],electrode.pre);heads,hidden=gru_forward(electrode.weights,encoded)
            output=dict(common,**policy(scores,electrode.threshold,electrode.policy),status='ok',reason='',model_id='electrode',model_version=electrode.version,
                model_name='电极末期预警 GRU-16',head=TARGETS[electrode.head_index],
                heads=[dict(key=k,label=TARGET_LABEL[k],score=float(v)) for k,v in zip(TARGETS,heads[0])],history_coverage=float(encoded[0,:,13].mean()),
                inputs=[dict(key=k,label=VALUE_LABEL[k],unit=VALUE_UNIT[k],value=float(v) if np.isfinite(v) else None,z=float(encoded[0,-1,i]),coverage=float(encoded[0,:,13+i].mean())) for i,(k,v) in enumerate(zip(VALUE_FIELDS,values[-1]))])
            self.results['electrode']=dict(status='ok',reason='',timestamp=common['origin'],electrode=output,outputs=None,
                neural=electrode_payload(electrode,stamp,encoded[0],hidden[0],heads[0],output['alarm_active']))
        if n<MIN_ORIGINS:
            for key in self.ids():
                if key!='electrode':self.results[key]=empty('正在积累本喷枪加工基线',needed=(MIN_ORIGINS-n)*10)
            return
        life=self.service.life
        if life:
            x=feat[life.features].to_numpy(dtype=np.float32);model=life.models[-1];out=run_cycle(model,x,life.alpha)
            curve=1-np.cumprod(1-out['hazard_fused'],axis=1)
            life_result('life',life,out['quantiles'],out['horizons'],curve,out['warn'],model['threshold'],life.policy,out['z'],x,life.features)
            self.results['life']['neural']=life_payload(life,model,stamp,out['z'][-1],out['hazard_fused'][-1])
        bundle=self.service.survival
        if bundle:
            model=bundle.fold_models[-1];x=feat[bundle.features].to_numpy(dtype=np.float32)
            cached=self._curves.setdefault('survival',{});done=len(next(iter(cached.values()))) if cached else 0
            positions=np.arange(done,n)
            z=sv.scale(channels,model['net']['seq_median'],model['net']['seq_spread'])
            if len(positions):
                out=sv.member_outputs(model,bundle.members,x,z,np.zeros(n,dtype=int),positions)
                for k,v in out.items():
                    if not k.startswith('hidden_'):cached.setdefault(k,[]).extend(v.tolist())
            outputs={k:np.asarray(v) for k,v in cached.items()}
            scaled=sv.scale(x,model['net']['median'],model['net']['spread'])
            for key,view in bundle.models.items():
                params=model['params'][key];warn=sv.warning(outputs,view.warn_members)
                out=sv.finish([outputs[k] for k in view.members],warn,params)
                life_result(key,bundle,out['quantiles'],out['horizons'],out['curve'],warn,params['threshold'],bundle.policy,scaled,x,bundle.features)
                self.results[key]['life'].update(base=np.asarray(params['base']).tolist(),base_weight=np.asarray(params['pool'])[:,0].tolist(),members=[dict(name=k,curve=outputs[k][-1].tolist(),weight=np.asarray(params['pool'])[:,i+1].tolist()) for i,k in enumerate(view.members)])
                if view.members==['net']:
                    actual=sv.member_outputs(model,['net'],x,z,np.zeros(n,dtype=int),np.asarray([n-1]))
                    self.results[key]['neural']=gru_payload(bundle,model,stamp,actual['hidden_net'][0],actual['net'][0])
