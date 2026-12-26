"""Load exactly one task and one role. Only X columns enter the model."""
from pathlib import Path
import pandas as pd
import numpy as np
import hashlib

ROOT = Path(__file__).resolve().parent
KEY = ["cycle_id", "segment_id", "timestamp"]
CYCLES = pd.read_csv(ROOT / "cycles.csv").set_index("cycle_id",verify_integrity=True)

def read_pair(cid):
    d = ROOT / cid
    x,y = (pd.read_parquet(d / (name+"_10s.parquet")).set_index(KEY,verify_integrity=True)
           for name in ("X","y"))
    if not x.index.equals(y.index):
        raise ValueError(cid)
    return x,y

def load(role,channel,clock="power",include_censored=False):
    """power/processing return second bounds. meter returns PLC minutes only."""
    if channel not in ("voltage","feed") or clock not in ("meter","power","processing"):
        raise ValueError((channel,clock))
    parts=[]
    for cid in CYCLES.index[CYCLES.role==role]:
        x,y=read_pair(cid)
        status=y[channel+"_status"]
        if clock=="meter":
            exact=y[channel+"_work_rul_min"]
            lo=exact.fillna(y[channel+"_work_lower_min"])
            hi=exact
        else:
            lo=y[channel+"_"+clock+"_lower_s"]
            hi=y[channel+"_"+clock+"_upper_s"]
        target=pd.DataFrame(dict(status=status,lower=lo,upper=hi))
        use=lo.notna() & (status.eq(1) | include_censored)
        if use.any():
            parts.append((x.loc[use],target.loc[use]))
    if not parts:
        raise ValueError("No matching labels for this role, channel and clock")
    return tuple(pd.concat(frames,verify_integrity=True) for frames in zip(*parts))

def load_target(role, channel, task="rul", early_weight=1.0):
    """Return X, target Series, sample weight. RUL in working minutes or 150-min class."""
    if channel not in ("voltage", "feed") or task not in ("rul", "alarm"):
        raise ValueError((channel, task))
    if not np.isfinite(early_weight) or early_weight <= 0 or (role != "train" and early_weight != 1):
        raise ValueError("Only training samples may be reweighted")
    name = channel + ("_estimate_min" if task == "rul" else "_within_150")
    parts = []
    for cid in CYCLES.index[CYCLES.role == role]:
        x,y = read_pair(cid)
        target = y[name].dropna().astype(float if task == "rul" else int)
        if target.empty:
            continue
        x = x.loc[target.index]
        reliable = x.gun_min.notna() | ((CYCLES.loc[cid,"left_censored"] == 0)
                                       & x.unobserved_power_h.le(600/3600))
        early = reliable & x.gun_min.fillna(x.observed_power_on_h*60).le(60)
        weight = pd.Series(np.where(early, early_weight, 1.),index=x.index,name="weight")
        parts.append((x,target,weight))
    if not parts:
        raise ValueError("No matching labels")
    return tuple(pd.concat(frames,verify_integrity=True) for frames in zip(*parts))

def check():
    hashes=ROOT/"SHA256SUMS.txt"
    for line in hashes.read_text(encoding="utf8").splitlines():
        digest,name=line.split("  ",1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for cid,r in CYCLES.iterrows():
        x,y=read_pair(cid)
        p=pd.read_parquet(ROOT/cid/"products.parquet").set_index("product_id",verify_integrity=True)
        assert len(x)==r.rows and set(x.index.get_level_values(0))=={cid}
        t=x.index.get_level_values(2)
        assert t.is_monotonic_increasing and t.is_unique
        assert (t>=p.loc[y.product_id,"start"].to_numpy()).all()
        assert (t<=p.loc[y.product_id,"end"].to_numpy()).all()
        assert p.voltage_event.astype(bool).equals(p.voltage_mean.lt(51))
        assert p.feed_event.astype(bool).equals(~p.feedrate_mean.between(9.1,11.1))
        assert np.isfinite(x.active_feedrate).all() and np.isfinite(x.Voltage).all()
        for ch in ("feed","voltage"):
            mask=y[ch+"_status"].eq(1)
            ev=y[ch+"_event_at"]
            assert mask.equals(ev.notna()) and mask.sum()==r[ch+"_timed"]
            assert (ev[mask]<=y.observed_until[mask]).all()
            assert np.allclose((ev-t).dt.total_seconds(),y[ch+"_calendar_s"],equal_nan=True)
            starts=np.asarray(p.loc[p[ch+"_event"],"start"],dtype="datetime64[ns]")
            stamps=t.to_numpy(dtype="datetime64[ns]")[mask]
            assert np.array_equal(starts[np.searchsorted(starts,stamps)],ev[mask].to_numpy())
            for k in ("power","processing"):
                a,b=(y[f"{ch}_{k}_{v}_s"] for v in ("lower","upper"))
                assert (a>=0).all() and (b[mask]>=a[mask]).all() and b[~mask].isna().all()
                assert (b[mask]<=y.loc[mask,ch+"_calendar_s"]).all()
            point=y[ch+"_estimate_min"]
            meter=y[ch+"_work_rul_min"]
            assert np.array_equal(point.notna(),mask)
            assert np.allclose(point,meter.fillna(y[ch+"_power_estimate_s"]/60),equal_nan=True)
            for clock in ("power","processing"):
                est=y[ch+"_"+clock+"_estimate_s"]
                low=y[ch+"_"+clock+"_lower_s"]
                high=y[ch+"_"+clock+"_upper_s"]
                assert est[~mask].isna().all() and est.between(low,high)[mask].all()
                assert ((high-low)[mask]==y.loc[mask,ch+"_gap_s"]).all()
            alarm=y[ch+"_within_150"]
            lo=meter.fillna(y[ch+"_work_lower_min"]).fillna(y[ch+"_power_lower_s"]/60)
            hi=meter.fillna(y[ch+"_power_upper_s"]/60)
            assert np.array_equal(alarm.eq(0).fillna(False),lo.gt(150))
            assert np.array_equal(alarm.eq(1).fillna(False),hi.le(150))
            assert alarm.count()==r[ch+"_alarm_rows"]
            assert y[ch+"_extended"].sum()==r[ch+"_extended"]
            assert np.allclose(point-150,y[ch+"_alarm_offset_min"],equal_nan=True)
            assert meter.count()==r[ch+"_meter"] and (meter.dropna()>=0).all()
            assert (meter.notna()==(mask & x.gun_min.notna())).all()
    for ch in ("voltage","feed"):
        for role in CYCLES.role.unique():
            x,y=load(role,ch,include_censored=True)
            assert len(x)==CYCLES.loc[CYCLES.role==role,"rows"].sum() and x.index.equals(y.index)
    print("OK",len(CYCLES),CYCLES.rows.sum())

if __name__=="__main__":
    check()
