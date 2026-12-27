"""Analytical 1 Hz view of archived CSV and the plant's change notifications.

Raw notifications stay in HistoryIndex. Here each second uses only notifications already
received by that second. Bad quality clears a value, and collector silence clears every
held value. An unchanged good OPC value stays valid. No future backfill is permitted.
"""
from collections import defaultdict
from functools import wraps
from pathlib import Path
import hashlib, json, logging, threading
import numpy as np
import pandas as pd
from domain.history_index import HOUR, MINUTE, local_ms
from domain.real_contract import REAL_KEYS, REAL_FIELDS, ENERGIZED_CURRENT, ACTIVE_FEEDRATE
from domain.real_data import RealDataStore, daily_table, iso

LOG = logging.getLogger(__name__)

def read_snapshot(method):
    @wraps(method)
    def locked(self,*args,**kwargs):
        with self._lock:return method(self,*args,**kwargs)
    if hasattr(method,'cache_clear'):locked.cache_clear=method.cache_clear
    return locked

def notification_frame(index, start_ms, end_ms, fields=REAL_KEYS, zone='Asia/Shanghai', gaps=None):
    """Inclusive whole-second grid. Unknown seconds/tags remain NaN, never zero."""
    ticks=np.arange((start_ms+999)//1000*1000,end_ms//1000*1000+1,1000,dtype='int64')
    keys=list(dict.fromkeys([*fields,'Current','Feedrate_1','Feedrate_2']))
    output=pd.DataFrame(index=np.arange(len(ticks)))
    output['timestamp']=pd.to_datetime(ticks,unit='ms',utc=True).tz_convert(zone).tz_localize(None)
    tags={t['key']:t['tag_id'] for t in index.tags() if t['key']}
    if not len(ticks):
        for key in keys: output[key]=pd.Series(dtype=float)
        return output
    # A silence is a whole minute with no collector notifications, across all tags.
    first=index.summary()['first_ms']
    if gaps is None:gaps=index.gaps(first or start_ms,end_ms+MINUTE,limit=100000)['rows']
    reset=np.zeros(len(ticks),dtype='int64')
    for gap in gaps:
        reset[ticks>=gap['start_ms']]=np.maximum(reset[ticks>=gap['start_ms']],gap['end_ms'])
    with index.connect() as db:
        for key in keys:
            tag=tags.get(key)
            if tag is None: output[key]=np.nan;continue
            before=db.execute('SELECT received_ms,history_id,numeric_value,quality FROM raw_events WHERE tag_id=? AND received_ms<? ORDER BY received_ms DESC,history_id DESC LIMIT 1',(tag,start_ms)).fetchone()
            rows=db.execute('SELECT received_ms,history_id,numeric_value,quality FROM raw_events WHERE tag_id=? AND received_ms>=? AND received_ms<=? ORDER BY received_ms,history_id',(tag,start_ms,end_ms)).fetchall()
            if before: rows=[before,*rows]
            if not rows: output[key]=np.nan;continue
            times=np.asarray([r[0] for r in rows],dtype='int64')
            values=np.asarray([r[2] if r[3]=='good' and r[2] is not None else np.nan for r in rows],dtype=float)
            at=np.searchsorted(times,ticks,side='right')-1
            seen=times[np.maximum(at,0)]
            valid=(at>=0)&(seen>=reset)
            output[key]=np.where(valid,values[np.maximum(at,0)],np.nan)
    # A sample exists only where the collector was observable, not in its silent minutes.
    # Do not invent a sampled row before the first notification in the archive.
    output=output.loc[(ticks>=reset)&(ticks>=(first or 0))].reset_index(drop=True)
    output['source_row']=np.arange(len(output),dtype=np.int32)+1
    output['invalid']=~np.isfinite(output[keys]).all(axis=1)
    output['energized']=output.Current>ENERGIZED_CURRENT
    for n in (1,2): output[f'feeder{n}']=output.energized&(output[f'Feedrate_{n}']>ACTIVE_FEEDRATE)
    zero=['Current','Power','Voltage','Cooling_water_flow','Cooling_water_inlet_temp.','Cooling_water_outlet_temp.','O2_Sensor']
    output['zero_bundle']=output[[k for k in zero if k in output]].eq(0).all(axis=1) if all(k in output for k in zero) else False
    return output

class SiteDataStore(RealDataStore):
    """Original UI/AI contract, with an immutable snapshot refreshed in the background."""
    def __init__(self, archive, index, cache, zone='Asia/Shanghai'):
        super().__init__(archive.source,cache)
        self._lock=threading.RLock()
        self.archive,self.history,self.zone=archive,index,zone
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self._live_files=[];self.stop=threading.Event();self.worker=None

    def start(self):
        self.archive.start()
        if self.worker is None:
            self._status.update(state='indexing',message='正在整理历史与现场数据')
            self.worker=threading.Thread(target=self._loop,name='site-analytical-index',daemon=True);self.worker.start()

    def status(self):
        archive=self.archive.status()
        if not archive['ready']:
            return dict(archive,message='历史 CSV：'+archive['message'])
        return super().status()

    def close(self):
        self.stop.set()
        if self.worker: self.worker.join(timeout=5)

    def _loop(self):
        while not self.stop.is_set():
            try:
                if self.archive.status()['ready']: self.refresh()
            except Exception:
                LOG.exception('Site analytical index update failed')
                if self.manifest is None: self._status.update(state='error',message='现场分析索引失败')
            self.stop.wait(30)

    def refresh(self):
        summary=self.history.summary()
        if self.manifest and self.manifest.get('history_watermark')==summary['committed_history_id']:return
        self.rules,self.annotations=self.archive.rules,self.archive.annotations
        if summary['first_ms'] is None:
            self.manifest=self.archive.manifest;self.events=self.archive.events;self._status.update(state='ready');return
        hours=self.history.hours(summary['first_ms']//HOUR*HOUR,summary['last_ms']+1)
        gaps=self.history.gaps(summary['first_ms'],summary['last_ms']+MINUTE,limit=100000)['rows']
        self._status.update(total=len(hours),completed=0)
        infos=[];events=[]
        for n,hour in enumerate(hours):
            if self.stop.is_set(): return
            a=hour['t'];b=min(a+HOUR-1,summary['last_ms'])
            signature=hashlib.sha256(json.dumps([a,b,hour,self.rules,'causal-1hz-v2']).encode()).hexdigest()[:20]
            cache=self.cache/(str(a)+'-'+signature+'.parquet');meta=cache.with_suffix('.json')
            if meta.exists() and cache.exists():
                saved=json.loads(meta.read_text(encoding='utf-8'));info=saved['info'];ev=saved['events']
            else:
                f=notification_frame(self.history,a,b,zone=self.zone,gaps=gaps)
                if f.empty: continue
                name='kepware/'+iso(f.timestamp.iloc[0])[:10]+'/'+str(a)+'.parquet'
                ev=[];bad=~np.isfinite(f[REAL_KEYS]);invalid=int(bad.to_numpy().sum())
                info=dict(id=1000000+a//HOUR,name=name,bytes=0,rows=len(f),empty=False,start=iso(f.timestamp.min()),end=iso(f.timestamp.max()),
                    energized_rows=int(f.energized.sum()),quality=dict(invalid_cells=invalid,invalid_rows=int(f.invalid.sum()),zero_bundle_rows=int(f.zero_bundle.sum()),inversion_rows=0),
                    stats={k:self._stats(f[k]) for k in REAL_KEYS},rules={},derived=True,notifications=hour['events'])
                for key in REAL_KEYS:
                    self._append_runs(ev,f,bad[key],'quality',key,'质量未知、坏质量或尚无有效通知',name)
                self._append_runs(ev,f,f.zero_bundle,'quality','multiple','电气与冷却读数同步归零（待核实）',name)
                for rule in self.rules:
                    values=f[rule['field']];eligible=f[rule['scope']]&values.notna()
                    mask=eligible&((values<rule['low'])|((values>rule['high']) if rule['high'] is not None else False))
                    info['rules'][rule['field']]=dict(count=int(mask.sum()),eligible=int(eligible.sum()))
                    self._append_runs(ev,f,mask,'threshold',rule['field'],rule['label'],name)
                temporary=cache.with_suffix('.partial');f.to_parquet(temporary,index=False,compression='zstd');temporary.replace(cache)
                meta.write_text(json.dumps(dict(info=info,events=ev),ensure_ascii=False,allow_nan=False),encoding='utf-8')
            info=dict(info,cache_file=cache.name);infos.append(info);events.extend(ev)
            self._status.update(completed=n+1)
        archive=self.archive.manifest
        files=[*archive['files'],*infos];totals=defaultdict(int,archive['totals'])
        for info in infos:
            totals['rows']+=info['rows'];totals['energized_rows']+=info['energized_rows']
            for k in ('invalid_cells','invalid_rows','zero_bundle_rows'):totals[k]+=info['quality'][k]
        for gap in gaps:
            a=pd.Timestamp(gap['start_ms'],unit='ms',tz='UTC').tz_convert(self.zone).tz_localize(None)
            b=pd.Timestamp(gap['end_ms'],unit='ms',tz='UTC').tz_convert(self.zone).tz_localize(None)
            events.append(dict(kind='gap',field='timestamp',start=iso(a-pd.Timedelta(seconds=1)),end=iso(b),count=1,missing=int((b-a).total_seconds()),detail='现场采集静默：整分钟没有任何测点通知',file='kepware'))
            totals['gap_count']+=1;totals['missing_seconds']+=int((b-a).total_seconds())
        # The interval between the CSV archive and the plant archive is not recorded.
        live_start=min((i['start'] for i in infos),default=archive['end'])
        gap_seconds=int((pd.Timestamp(live_start)-pd.Timestamp(archive['end'])).total_seconds())-1
        if gap_seconds>0:
            events.append(dict(kind='gap',field='timestamp',start=archive['end'],end=live_start,count=1,missing=gap_seconds,detail='两份来源之间未提供记录',file='archive → kepware'))
            totals['gap_count']+=1;totals['missing_seconds']+=gap_seconds
        merged_events=self._merge_events(pd.concat([self.archive.events,pd.DataFrame(events,columns=self.archive.events.columns)],ignore_index=True))
        manifest=dict(archive,files=files,totals=dict(totals),file_count=len(files),end=max(f['end'] for f in files if f['rows']),
            fingerprint=archive['fingerprint']+':'+str(summary['committed_history_id']),source='archive_and_kepware',
            notes=['历史 CSV 保留原始秒级记录；现场通知按已知值生成 1 Hz 分析样本，非原始通知数。','时区 Asia/Shanghai；Good 值保持至变化或坏质量，采集静默后等待新通知。'],
            zone=self.zone,history_watermark=summary['committed_history_id'])
        with self._lock:
            self._live_files=infos;self.events=merged_events;self.manifest=manifest
            self._status.update(state='ready',message='历史与现场数据已就绪')
            for method in ('analysis','anomaly_summary','annotated_episodes','data_quality'):
                getattr(self,method).cache_clear()
            # Queries hold the same lock, so no request can lose an in-use generation.
            keep={info['cache_file'] for info in infos}
            for old in self.cache.glob('*.parquet'):
                if old.name not in keep:
                    old.unlink();old.with_suffix('.json').unlink(missing_ok=True)

    @read_snapshot
    def frame(self,start,end,fields,scope='all',file_ids=None):
        frames=[]
        if start<=self.archive.manifest['end']:
            frames.append(self.archive.frame(start,end,fields,scope,file_ids))
        columns=list(dict.fromkeys(['timestamp','source_row','invalid','zero_bundle','energized','feeder1','feeder2',*fields]))
        for info in self._live_files:
            if info['end']<start or info['start']>end or (file_ids is not None and info['id'] not in file_ids):continue
            f=pd.read_parquet(self.cache/info['cache_file'],columns=columns)
            f=f.loc[(f.timestamp>=pd.Timestamp(start))&(f.timestamp<=pd.Timestamp(end))]
            if scope!='all':f=f.loc[f[scope]]
            f=f.assign(source_file=info['name']);frames.append(f)
        if not frames:return pd.DataFrame(columns=columns+['source_file'])
        return pd.concat(frames,ignore_index=True).sort_values('timestamp',kind='stable').reset_index(drop=True)

    @read_snapshot
    def _columns(self,columns,scope):
        parts=[self.archive._columns(columns,scope)]
        for info in self._live_files:
            keys=list(dict.fromkeys([*columns,*([scope] if scope!='all' else [])]))
            f=pd.read_parquet(self.cache/info['cache_file'],columns=keys)
            if scope!='all':f=f.loc[f[scope]]
            parts.append(f[columns])
        return pd.concat(parts,ignore_index=True)

    def daily_stats(self,field,scope='all'):return daily_table(self._columns(['timestamp',field],scope),field)
    def times(self,scope='all'):return np.sort(self._columns(['timestamp'],scope).timestamp.to_numpy(dtype='datetime64[ns]').astype('int64'))

    overview=read_snapshot(RealDataStore.overview)
    analysis=read_snapshot(RealDataStore.analysis)
    series=read_snapshot(RealDataStore.series)
    anomaly_summary=read_snapshot(RealDataStore.anomaly_summary)
    highlights=read_snapshot(RealDataStore.highlights)
    annotated_episodes=read_snapshot(RealDataStore.annotated_episodes)
    annotated_event_page=read_snapshot(RealDataStore.annotated_event_page)
    event_page=read_snapshot(RealDataStore.event_page)
    data_quality=read_snapshot(RealDataStore.data_quality)
