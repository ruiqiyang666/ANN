"""Compare raw notification reconstruction with direct input on recorded sensor values."""
from pathlib import Path
import json
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import torch
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/"candidate"))
from inference.booth2_history import SiteForecast, PreparedHistory


def run():
    package=here.parent/"company-booth2-display-20261211"/"package"
    seconds=pd.read_parquet(package/"sample_data/context/seconds.parquet")
    active=seconds.Current.gt(100)&seconds.Power.gt(5)&(seconds.Station_1.abs().gt(50)|seconds.Station_2.abs().gt(50))
    breaks=seconds.timestamp.diff().ne(pd.Timedelta(seconds=1)) | seconds.segment_id.ne(seconds.segment_id.shift())
    within=seconds.groupby(breaks.cumsum()).cumcount()
    gate=active & active.shift(1,fill_value=False) & active.shift(2,fill_value=False)
    stop=seconds.index[gate & within.ge(850) & seconds.timestamp.dt.second.mod(10).eq(0)][0]
    s=seconds.iloc[stop-850:stop+1].reset_index(drop=True).copy()
    assert s.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all()
    ms=(s.timestamp.dt.tz_localize("Asia/Shanghai").astype("int64")//1_000_000).to_numpy()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        dbfile=root/"events.sqlite3"
        site=SiteForecast(package)
        fields=site.prepared.fields
        con=sqlite3.connect(dbfile)
        con.executescript("""CREATE TABLE tags(tag_id INTEGER PRIMARY KEY,name TEXT,canonical_key TEXT);
        CREATE TABLE raw_events(history_id INTEGER PRIMARY KEY,received_ms INTEGER,tag_id INTEGER,numeric_value REAL,quality TEXT,source_id TEXT,source_epoch TEXT,archive_key TEXT,value_json TEXT);
        CREATE INDEX tag_clock ON raw_events(tag_id, received_ms);
        CREATE TABLE ingest_cursor(archive_key TEXT,committed_history_id INTEGER);""")
        con.executemany("INSERT INTO tags VALUES(?,?,?)",[(i+1,k,k) for i,k in enumerate(fields)]+[(40,"Gun_ID.DATA",None),(41,"Gun_Hours",None),(42,"heartbeat",None)])
        pre=int(ms[0])
        events=[]
        def add(t,tag,value):
            good=value is not None
            numeric=float(value) if good and not isinstance(value,str) else None
            events.append((len(events)+1,int(t),tag,numeric,"good" if good else "bad","recorded","1","qa",json.dumps(value)))
        add(pre-2000,40,"old");add(pre-1800,41,3.);add(pre-1200,40,"field-fixture");add(pre,41,0.)
        last={}
        for t,values in zip(ms,s[fields].itertuples(index=False,name=None)):
            for i,value in enumerate(values):
                v=float(value) if np.isfinite(value) else None
                if i not in last or last[i]!=v:
                    add(t,i+1,v);last[i]=v
            add(t,42,1.)
        add(ms[-1]+900,42,1.)
        con.executemany("INSERT INTO raw_events VALUES(?,?,?,?,?,?,?,?,?)",events)
        con.execute("INSERT INTO ingest_cursor VALUES('qa',?)",(len(events),));con.commit();con.close()
        cutoff=int(ms[-1]+900)
        result=site.run(dbfile,"qa","field-fixture",cutoff)
        assert result["status"]=="ok",result
        cycle="PLC-field-fixture-4"
        grid=site.grid.frame(cycle)
        np.testing.assert_allclose(grid[fields],s[fields],equal_nan=True,rtol=0,atol=0)
        assert grid.timestamp.equals(s.timestamp)
        s["cycle_id"]=cycle;s["segment_id"]=1
        ref=PreparedHistory(package,root/"ref").predict(s,cycle,pd.to_datetime(cutoff,unit="ms",utc=True))["booth2"]
        for key in ("voltage","feed"):
            actual=result["booth2"][key]
            assert actual["predicted_remaining_min"]==ref[key]["predicted_remaining_min"] and actual["notification_id"]==ref[key]["notification_id"]
        assert site.run(dbfile,"qa","unregistered",cutoff)["status"]=="waiting_cycle"
        assert site.run(dbfile,"qa","field-fixture",cutoff+31000)["status"]=="history_delayed"
        assert site.run(dbfile,"qa","field-fixture",cutoff)["booth2"]==result["booth2"]
        from api.booth2_live import Booth2Live
        with patch.dict("os.environ",{"PHASE2_BOOTH2_PACKAGE":str(package)}), patch(
            "api.booth2_live.time",SimpleNamespace(time=lambda:cutoff/1000)
        ):
            live=Booth2Live(SimpleNamespace(path=dbfile,archive_key="qa"))
            sample={"connected":True,"gun_id":"field-fixture",
                    "values":[{"key":k,"quality":"good","value":float(s[k].iloc[-1])} for k in ("Current","Power","Station_1","Station_2")]}
            try:
                assert live.current(sample,True)["status"]=="waiting_history"
                live.future.result(timeout=60)
                selected=live.current(sample,True)
                assert selected["status"]=="ok" and selected["booth2"]==result["booth2"]
                off = dict(sample, values=[dict(row, value=0.) if row["key"]=="Power" else row for row in sample["values"]])
                quiet = dict(sample, values=[dict(row, value=0.) if row["key"].startswith("Station") else row for row in sample["values"]])
                with patch("api.booth2_live.time", SimpleNamespace(time=lambda:(cutoff+45000)/1000)):
                    for row, status in [(off,"unpowered"),(quiet,"idle")]:
                        held=live.current(row,True)
                        assert held["status"]==status
                        assert held.get("booth2"), "Pausing discards the last verified processing prediction"
                        note=held["booth2"]
                        assert note["stale"] and note["data_age_seconds"]>30
                        for key in ("voltage","feed"):
                            assert note[key]["status"]=="paused_stale"
                            assert {k:v for k,v in note[key].items() if k!="status"}=={k:v for k,v in selected["booth2"][key].items() if k!="status"}
                    assert not live.current(dict(off,gun_id="new-registration"),True).get("booth2")
                assert not live.current(dict(sample,connected=False),True).get("booth2")
                assert live.current(dict(sample,connected=False),True)["status"]=="offline"
                assert live.current(sample,False)["status"]=="stalled"
            finally:
                live.close()
        with patch.dict("os.environ",{"PHASE2_BOOTH2_PACKAGE":str(package)}), patch("api.booth2_live.time",SimpleNamespace(time=lambda:cutoff/1000)):
            cold=Booth2Live(SimpleNamespace(path=dbfile,archive_key="qa"))
            try:
                assert cold.current(off,True)["status"]=="unpowered"
                assert cold.future is not None,"Opening the selector during a pause must fetch actual last processing history"
                cold.future.result(timeout=60)
                restored=cold.current(off,True)
                assert restored["status"]=="unpowered" and restored["booth2"]==result["booth2"]
                with patch("api.booth2_live.time", SimpleNamespace(time=lambda:cutoff/1000+180)):
                    assert not cold.current(off,True).get("booth2"), "Revalidate the cycle after an unobserved gap, even if the gun name is the same"
            finally:
                cold.close()
        report={"paused_retains_last_prediction":True,"cold_pause_uses_archive":True,"recorded_seconds":len(grid),"sensor_fields":len(fields),"notifications":len(events),
                "channels_match":True,"retry_match":True,"identity_and_delay_checked":True,"background_worker_matches":True,
                "source":"recorded L004 sensor values, constructed registration and reset"}
        print(json.dumps(report));(here/"archive-verification.json").write_text(json.dumps(report,indent=2),"utf-8")

if __name__=="__main__":
    run()
