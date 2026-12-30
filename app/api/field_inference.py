"""Build the model's causal 1 Hz inputs from observed collector notifications."""

import logging
import math
import queue
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd

from api.field_live import read_snapshot, timestamp
from inference.field_features import build_features
from inference.field_products import RULES, extract_products

LOG = logging.getLogger(__name__)
POLL_SECONDS = 0.3
FINALIZE_LAG = 2
MAX_AGE_SECONDS = 5
MIN_WINDOW = 120
MAX_ROWS = 8 * 3600
PRODUCT_HISTORY = 3 * 3600 + 2
CURRENT, POWER = 4, 5
MIN_CURRENT, MIN_POWER = 100, 5


def waiting(status, reason, needed=None):
    return {"status": status, "reason": reason, "needed": needed,
            "outputs": None, "neural": None, "features": []}


def product_history(fields, t, observed):
    keep = observed[-PRODUCT_HISTORY:]
    times = t[-PRODUCT_HISTORY:]
    d = pd.DataFrame(keep, columns=fields).loc[np.isfinite(keep).any(axis=1)].reset_index(drop=True)
    d["timestamp"] = pd.to_datetime(times[np.isfinite(keep).any(axis=1)], unit="s")
    d["timestamp_conflict"] = False
    d["source_id"] = "live"
    d["source_row"] = d.index
    products = extract_products(d, RULES)
    for product in products:
        span = int((product["end"] - product["start"]).total_seconds()) + 1
        # A missing station observation must not be interpreted as a stopped station.
        edge = d["timestamp"].searchsorted(product["start"])
        end = d["timestamp"].searchsorted(product["end"], side="right")
        station = d[f"Station_{product['station']}"]
        edges_valid = edge > 0 and end < len(d) and pd.notna(station.iloc[edge - 1]) and pd.notna(station.iloc[end])
        product["label_valid"] = int(product["label_valid"] and edges_valid and span - product["samples"] <= 2)
    return pd.DataFrame(products)


class LiveInference:
    def __init__(self, service):
        self.service = service
        self.gun = None
        self.fields = service.bundle.field_keys if service is not None else []
        self.indices = {key: index for index, key in enumerate(self.fields)}
        self.reset()

    def reset(self, reason='initial'):
        self.reset_count = getattr(self, 'reset_count', 0) + 1
        self.last_reset_reason = reason
        self.pending = {}
        self.rows = []
        self.times = []
        self.finalized = None
        self.last_observation = None
        self.truncated = False
        self.cached = None
        self.operations=[];self.operation_start=None;self.off_start=None;self.was_powered=False
        self.energy=0.;self.charge=0.

    def _finish_through(self, cutoff):
        for second in range(self.finalized + 1, cutoff + 1):
            values = self.pending.pop(second, {})
            if values:
                self.last_observation = second
            elif self.last_observation is None or second - self.last_observation >= 2:
                if self.rows:
                    self.reset_count += 1
                    self.last_reset_reason = 'observation_gap'
                self.rows.clear()
                self.times.clear()
                self.cached = None
                self.truncated = False
                self.operations.clear();self.operation_start=None;self.off_start=None;self.was_powered=False;self.energy=0.;self.charge=0.
                continue
            row = np.full(len(self.fields), np.nan, dtype="float32")
            for index, (_, value) in values.items():
                row[index] = value
            powered=bool(row[CURRENT]>MIN_CURRENT and row[POWER]>MIN_POWER)
            if self.operation_start is None:self.operation_start=second;self.off_start=second
            if not powered and self.was_powered:self.off_start=second
            if powered and not self.was_powered and second-self.off_start>=60:
                self.operation_start=second;self.energy=0.;self.charge=0.
            if powered:self.energy+=float(row[POWER])/3600;self.charge+=float(row[CURRENT])/3600
            self.was_powered=powered
            if len(self.rows)==MAX_ROWS:
                self.rows.pop(0);self.times.pop(0);self.operations.pop(0)
            self.rows.append(row);self.times.append(second)
            self.operations.append(((second-self.operation_start)/3600,self.energy,self.charge))
        self.finalized = cutoff

    def consume(self, sample, now):
        if not sample["connected"]:
            # A failed HTTP poll is not proof that the observed second stream has
            # a gap. Hide the output now, but let the next good snapshot establish
            # continuity. _finish_through still clears a real >=2-second gap,
            # and the timestamp/gun guards below still isolate new histories.
            self.cached = None
            return waiting("offline", "采集服务未连接")
        # Identity is metadata for history isolation, never a model input feature.
        # Legacy synthetic callers without an identity field retain their old contract.
        if 'gun_id' in sample:
            gun = sample.get('gun_id')
            if not isinstance(gun, str) or not gun.strip():
                self.reset('missing_gun'); self.gun = None
                return waiting('waiting_cycle', '等待有效喷枪编号')
            gun = gun.strip()
            if gun != self.gun:
                self.reset('gun_changed'); self.gun = gun
        if self.service is None:
            return waiting("model_unavailable", "28 参数模型包未加载")
        cutoff = math.floor(now) - FINALIZE_LAG
        if self.finalized is None or abs(cutoff - self.finalized) > MAX_AGE_SECONDS:
            self.reset('clock_or_observation_gap' if self.finalized is not None else 'first_observation')
            self.finalized = cutoff
        latest = {}
        for field in sample["values"]:
            at = timestamp(field["received_at"])
            key, value = field["key"], field["value"]
            if key not in self.indices:
                continue
            if at is None or value is None:
                second=math.floor(now)
                if self.finalized<second:
                    self.pending.setdefault(second,{})[self.indices[key]]=(now,float('nan'))
                continue
            observed_at = at.timestamp()
            age = now - observed_at
            # OPC UA holds a good value until it changes. Collector heartbeat, not
            # notification age, determines whether its current state is connected.
            if 0 <= age:
                latest[key] = value
            second = math.floor(now)
            if self.finalized < second <= math.floor(now):
                bucket = self.pending.setdefault(second, {})
                index = self.indices[key]
                if index not in bucket or observed_at > bucket[index][0]:
                    bucket[index] = observed_at, value
        self._finish_through(cutoff)

        current = latest.get("Current")
        power = latest.get("Power")
        if (current is not None and current <= MIN_CURRENT) or (power is not None and power <= MIN_POWER):
            self.cached = None
            return waiting("unpowered", "设备未带电")
        if current is None or power is None:
            self.cached = None
            return waiting("waiting_samples", "等待新鲜的电流与功率读数")
        if self.truncated:
            return waiting("history_limit", "连续采样达到缓存上限，等待新的采样段")
        if len(self.rows) < MIN_WINDOW:
            return waiting("warming_up", "正在积累连续采样", MIN_WINDOW - len(self.rows))

        for pos in range(len(self.rows) - 1, max(len(self.rows) - 4, MIN_WINDOW - 2), -1):
            stamp = self.times[pos]
            row = self.rows[pos]
            if stamp % 2 or now - stamp > MAX_AGE_SECONDS:
                continue
            if row[CURRENT] > MIN_CURRENT and row[POWER] > MIN_POWER:
                return self._predict(pos, stamp)
        return waiting("waiting_samples", "等待同一秒内有效的电流与功率采样")

    def _predict(self, pos, stamp):
        if self.cached is not None and self.cached["seq"] == stamp:
            return self.cached
        # Pass only samples and products available by this prediction time.
        observed = np.asarray(self.rows[:pos + 1])
        t = np.asarray(self.times[:pos + 1], dtype="int64")
        seen = np.isfinite(observed)
        indices = np.arange(len(t))[:, None]
        previous = np.maximum.accumulate(np.where(seen, indices, -1), axis=0)
        values = observed.copy()  # each row already holds the collector's known current values
        names, features = build_features(
            self.fields, t, values, seen, np.zeros(len(t), dtype="int64"),
            np.asarray([pos]), product_history(self.fields, t, observed),
        )
        if names != list(self.service.bundle.feature_names) or np.isinf(features).any():
            raise ValueError("Live features differ from the frozen model's input contract")
        row = features[0]
        # Preserve operation-to-date totals while retaining a bounded window for trends.
        for key,value in zip(('observed_operation_hours','observed_operation_kwh','observed_operation_amp_hours'),self.operations[pos]):
            row[names.index(key)]=value
        inputs = {key: float(value) if np.isfinite(value) else None for key, value in zip(self.fields, observed[pos])}
        result = self.service.outputs_for_features(row, stamp, stamp, inputs, stamp)
        result["prediction_landmark"] = pd.Timestamp(stamp, unit="s", tz="UTC").isoformat()
        result["timestamp"] = result["prediction_landmark"]
        self.cached = {
            "status": "ok", "seq": stamp, "timestamp": result["timestamp"], "reason": "",
            "outputs": result, "features": [
                {"key": key, "value": float(value) if np.isfinite(value) else None}
                for key, value in zip(names, row)
            ],
            "neural": self.service.bundle.neural_for_features(row, stamp, stamp),
        }
        return self.cached


class FieldObserver:
    def __init__(self, service, index=None, state_path=None):
        from api.field_window import FieldWindow
        from api.booth2_live import Booth2Live
        self.booth2 = Booth2Live(index)
        self.display_window = FieldWindow()
        self.inference = LiveInference(service)
        from inference.live_models import LiveModels
        self.models = LiveModels(service, state_path or Path('/tmp/phase2-live-model-state.json')) if service else None
        self.history = index
        self.current = {"connected": False, "values": [], "source": "kepware",
                        "inference": waiting("offline", "等待现场采集")}
        self.last_update_monotonic = None
        self.last_timing = {}
        self.last_status = None
        self.stop = threading.Event()
        self.model_queue=queue.Queue(maxsize=120);self.model_results={};self.model_gun=None;self.queued_second=None
        self.model_worker=threading.Thread(target=self.poll_models,name='phase2-live-models',daemon=True)
        self.worker = threading.Thread(target=self.poll, name="phase2-field", daemon=True)

    def start(self):
        self.model_worker.start()
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=4)
        self.model_worker.join(timeout=4)
        self.booth2.close()

    def snapshot(self, model: str = "active"):
        result = dict(self.current)
        age = (time.monotonic() - self.last_update_monotonic
               if self.last_update_monotonic is not None else None)
        alive = self.worker.is_alive()
        healthy = alive and age is not None and age <= MAX_AGE_SECONDS
        result['observer'] = dict(healthy=healthy, thread_alive=alive,
                                  age_seconds=round(age, 3) if age is not None else None,
                                  **self.last_timing)
        result['inference_window'] = dict(rows=len(self.inference.rows), required_rows=MIN_WINDOW,
            last_observed_second=self.inference.last_observation,
            last_finalized_second=self.inference.finalized,
            reset_count=self.inference.reset_count, last_reset_reason=self.inference.last_reset_reason)
        if not healthy:
            # Never expose the last successful sample as a current observation
            # after a stalled/terminated polling worker, even if HTTP still works.
            reason = '实时采样未更新，等待采集恢复'
            result['connected'] = False
            result['inference'] = waiting('stalled', reason)
            result['values'] = [{**field, 'value': None, 'quality': 'missing'}
                                for field in result.get('values', [])]
            result['window'] = dict(rows=[], timestamp=None, resolution_ms=1000)
            result['models'] = {key: waiting('stalled', reason)
                                for key in (self.models.ids() if self.models else [])}
        available = ["active", *(self.models.ids() if self.models else [])]
        for alt_id in getattr(self.booth2, "alt_runners", {}).keys():
            if alt_id not in available:
                available.append(alt_id)
        if self.booth2.enabled:
            available.append("booth2_display")
        result["available_models"] = available
        result["model_id"] = model
        if model == "booth2_display" or (
            self.booth2.adapter_runner is not None
            and (model == "active" or model in getattr(self.booth2, "alt_runners", {}))
        ):
            result["inference"] = self.booth2.current(result, healthy, model=model)
        elif model != "active":
            result["inference"] = dict(result.get("models", {}).get(model, waiting("model_unavailable", "此模型没有可用的现场推理权重")))
            key = 'electrode' if model == 'electrode' else 'life'
            result['inference'].setdefault(key, dict(status=result['inference']['status'],reason=result['inference']['reason'],model_id=model))
        return result

    def warm_models(self):
        if not self.models or self.history is None: return
        from domain.site_data import notification_frame
        from domain.history_index import HOUR
        try:
            with self.history.connect() as db:
                tag=db.execute("SELECT tag_id FROM tags WHERE name='Gun_ID.DATA'").fetchone()
                if not tag:return
                last=db.execute('SELECT received_ms,value_json FROM raw_events WHERE tag_id=? AND quality=? ORDER BY received_ms DESC LIMIT 1',(tag[0],'good')).fetchone()
                if not last:return
                import json
                gun=json.loads(last[1])
                if not isinstance(gun,str) or not gun.strip():return
                prior=db.execute('SELECT received_ms FROM raw_events WHERE tag_id=? AND value_json<>? AND received_ms<? ORDER BY received_ms DESC LIMIT 1',(tag[0],last[1],last[0])).fetchone()
                start=db.execute('SELECT min(received_ms) FROM raw_events WHERE tag_id=? AND value_json=? AND received_ms>?',(tag[0],last[1],prior[0] if prior else 0)).fetchone()[0]
            end=self.history.summary()['last_ms']
            gaps=self.history.gaps(self.history.summary()['first_ms'],end+60000,limit=100000)['rows']
            if self.models.gun==gun.strip() and self.models.last is not None:
                start=max(start,self.models.last*1000-60000)
            tail=pd.DataFrame()
            for a in range(start//HOUR*HOUR,end+1,HOUR):
                if self.stop.is_set():return
                frame=notification_frame(self.history,max(start,a),min(a+HOUR-1,end),zone='UTC',gaps=gaps)
                frame=pd.concat([tail,frame],ignore_index=True)
                active=(frame.Current>100)&(frame.Power>5)&((frame.Station_1>50)^(frame.Station_2>50))&((frame.Feedrate_1>0)^(frame.Feedrate_2>0))
                seconds=frame.timestamp.astype('int64').to_numpy()//10**9
                changed=active.ne(active.shift(fill_value=False)).to_numpy()
                for i in np.flatnonzero(changed | (seconds%10==0)):
                    if i<len(tail):continue
                    # State transitions plus the 10 s grid suffice; expensive scoring is done once.
                    self.models.consume(frame.iloc[max(0,i-59):i+1],gun.strip(),bool(prior),score=False)
                tail=frame.tail(59)
            self.models.evaluate();self.models.save()
        except Exception:
            LOG.exception('Live-model history warm-up failed')

    def poll_models(self):
        self.warm_models()
        while not self.stop.is_set():
            try:frame,gun=self.model_queue.get(timeout=.5)
            except queue.Empty:continue
            if not self.models:continue
            try:
                result=self.models.consume(frame,gun)
                self.model_results=dict(result);self.model_gun=gun
            except Exception:
                LOG.exception('Live auxiliary models failed')
                self.model_results={key:waiting('error','实时特征或模型计算失败') for key in self.models.ids()}

    def poll(self):
        while not self.stop.is_set():
            start = time.monotonic()
            sample = {"connected": False, "values": [], "source": "kepware", "generated_at": None}
            try:
                sample = read_snapshot()
                collected = time.monotonic()
                sample['window'] = self.display_window.observe(sample, time.time())
                sample["inference"] = self.inference.consume(sample, time.time())
                self.last_timing = dict(collection_ms=round((collected-start)*1000,2),
                    inference_ms=round((time.monotonic()-collected)*1000,2))
                if self.models:
                    if sample['connected'] and self.inference.times:
                        frame=pd.DataFrame(self.inference.rows[-61:],columns=self.inference.fields)
                        frame.insert(0,'timestamp',pd.to_datetime(self.inference.times[-61:],unit='s'))
                        if self.queued_second!=self.inference.times[-1]:
                            if self.model_queue.full():
                                while not self.model_queue.empty():
                                    try:self.model_queue.get_nowait()
                                    except queue.Empty:break
                                self.model_results={key:waiting('warming_up','模型计算滞后，等待新窗口') for key in self.models.ids()}
                            self.model_queue.put_nowait((frame,sample.get('gun_id')));self.queued_second=self.inference.times[-1]
                        sample['models']=dict(self.model_results) if self.model_gun==sample.get('gun_id') else {}
                        for key in self.models.ids():
                            result=sample['models'].get(key)
                            if not result:sample['models'][key]=waiting('warming_up','正在准备模型历史')
                            elif result.get('status')=='ok':
                                at=timestamp(result.get('timestamp'))
                                if at is None or time.time()-at.timestamp()>20:
                                    sample['models'][key]=waiting('warming_up','等待当前加工原点的预测')
                        values={v['key']:v['value'] for v in sample['values']}
                        gate=[values.get(k) for k in ('Current','Power','Station_1','Station_2','Feedrate_1','Feedrate_2')]
                        if not sample.get('gun_id'):
                            sample['models']={key:waiting('waiting_cycle','等待有效喷枪编号') for key in self.models.ids()}
                        elif any(v is None or not math.isfinite(v) for v in gate):
                            sample['models']={key:waiting('waiting_samples','加工状态参数质量不足') for key in self.models.ids()}
                        elif not (gate[0]>100 and gate[1]>5 and ((gate[2]>50)^(gate[3]>50)) and ((gate[4]>0)^(gate[5]>0))):
                            sample['models']={key:waiting('idle','当前不在确认加工时段') for key in self.models.ids()}
                    else:
                        sample['models']={key:(waiting('warming_up','正在积累现场采样') if sample['connected']
                                              else waiting('offline','采集服务未连接')) for key in self.models.ids()}
            except Exception:
                # A bad observation or feature must not permanently terminate
                # this independent polling worker. Publish failure and retry.
                LOG.exception("Live feature or model evaluation failed")
                sample["inference"] = waiting("error", "实时特征或模型计算失败")
                sample['models'] = {key: waiting('error', '实时特征或模型计算失败')
                                    for key in (self.models.ids() if self.models else [])}
            status = sample.get('inference', {}).get('status')
            if status != self.last_status:
                LOG.warning('Default live inference status %s -> %s: reason=%s rows=%s resets=%s last_reset=%s timing=%s',
                    self.last_status, status, sample.get('inference', {}).get('reason'),
                    len(self.inference.rows), self.inference.reset_count, self.inference.last_reset_reason, self.last_timing)
                self.last_status = status
            self.current = sample
            self.last_update_monotonic = time.monotonic()
            self.stop.wait(max(0, POLL_SECONDS - (time.monotonic() - start)))
