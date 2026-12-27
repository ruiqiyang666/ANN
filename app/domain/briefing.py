"""Overview briefing: the latest instrument day plus maintenance-calendar proposals.

Everything here is computed by the program from the real-data index; no language
model is involved, so the briefing loads in about a second and every number can
be opened in the data center.

Gun-change proposals are a heuristic, not a fault label. Over its service life
the plasma gun's steady-state voltage at constant current tends to creep upward;
a fresh gun starts lower. A sustained downward step of the steady voltage between
two energized runs at the same current set point is therefore flagged as a
possible gun change. The proposal carries the evidence and stays a draft until a
person confirms it in the calendar.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from domain.real_data import iso

RUN_GAP_SECONDS = 600  # a gun change needs a real stop; shorter pauses stay one run
SETTLE_SECONDS = 120  # ignore the arc start-up
EDGE_MINUTES = 20  # compare the last/first minutes of neighbouring runs
MIN_STEADY_ROWS = 300
STEP_VOLTS = -1.5  # first minutes after vs last minutes before
HOLD_VOLTS = -1.0  # median of the following run vs last minutes before
NEXT_VOLTS = -0.5  # and the run after that, so a single low run is not enough
CURRENT_BAND = 0.01


def _day_summary(store, day):
    start, end = f"{day['date']}T00:00:00", f"{day['date']}T23:59:59"
    summary = store.anomaly_summary(start, end, "all")
    quality = store.data_quality(start, end, "all", 0, 1)["summary"]
    rules = sorted((r for r in summary["rules"] if r["samples"]), key=lambda r: -r["samples"])
    return dict(
        date=day["date"],
        recorded_hours=round(day["rows"] / 3600, 1),
        energized_hours=round(day["energized"] / 3600, 1),
        threshold_samples=summary["affected_rows"],
        rules=[
            dict(
                field=r["field"],
                label=r["label"],
                low=r["low"],
                high=r["high"],
                samples=r["samples"],
                episodes=r["episodes"],
            )
            for r in rules[:4]
        ],
        invalid_values=quality["invalid_values"],
        zero_rows=quality["zero_rows"],
        gaps=quality["gap_count"],
    )


def day_report(store, date):
    """One recorded day, with the energized-hours mean of the 7 recorded days before it."""
    days = [d for d in store.overview()["days"] if d["rows"]]
    index = next(i for i, d in enumerate(days) if d["date"] == date)
    recent = [d for d in days[max(0, index - 7) : index] if d["energized"]]
    baseline = (
        round(sum(d["energized"] for d in recent) / len(recent) / 3600, 1) if recent else None
    )
    return dict(
        latest=_day_summary(store, days[index]),
        energized_baseline_hours=baseline,
        baseline_days=len(recent),
    )


@lru_cache(maxsize=2)
def _runs(store, fingerprint):
    return _steady_runs(store)


def _steady_runs(store):
    frame = store.frame(
        store.manifest["start"], store.manifest["end"], ["Voltage", "Current"], "energized"
    )
    if frame.empty:
        return []
    gap = frame.timestamp.diff().dt.total_seconds().fillna(np.inf) > RUN_GAP_SECONDS
    frame = frame.assign(_run=gap.cumsum())
    edge = pd.Timedelta(minutes=EDGE_MINUTES)
    runs = []
    for _, run in frame.groupby("_run"):
        run = run[run.timestamp >= run.timestamp.iloc[0] + pd.Timedelta(seconds=SETTLE_SECONDS)]
        if len(run) < MIN_STEADY_ROWS:
            continue
        current = run.Current.median()
        steady = run[(run.Current - current).abs() <= current * CURRENT_BAND].dropna(
            subset=["Voltage"]
        )
        if len(steady) < MIN_STEADY_ROWS:
            continue
        first, last = steady.timestamp.iloc[0], steady.timestamp.iloc[-1]
        runs.append(
            dict(
                start=first,
                end=last,
                current=float(current),
                head=float(steady[steady.timestamp <= first + edge].Voltage.median()),
                tail=float(steady[steady.timestamp >= last - edge].Voltage.median()),
                median=float(steady.Voltage.median()),
            )
        )
    return runs


def _voltage_candidates(store):
    runs = _runs(store, store.manifest["fingerprint"])
    found = []
    for i in range(1, len(runs)):
        before, after = runs[i - 1], runs[i]
        if abs(after["current"] - before["current"]) > before["current"] * CURRENT_BAND:
            continue  # a set-point change explains a voltage change
        later = runs[i + 1] if i + 1 < len(runs) else None
        step = after["head"] - before["tail"]
        hold = after["median"] - before["tail"]
        following = None if later is None else later["head"] - before["tail"]
        if step > STEP_VOLTS or hold > HOLD_VOLTS:
            continue
        if following is not None and following > NEXT_VOLTS:
            continue
        found.append(
            dict(
                date=after["start"].date().isoformat(),
                before_end=iso(before["end"]),
                after_start=iso(after["start"]),
                voltage_before=round(before["tail"], 1),
                voltage_after=round(after["head"], 1),
                step_volts=round(step, 1),
                current=round(after["current"]),
                strength="clear" if step <= -2.5 else "moderate",
                link=dict(
                    start=iso(before["end"] - pd.Timedelta(hours=1)),
                    end=iso(after["start"] + pd.Timedelta(hours=1)),
                    fields=["Voltage", "Current"],
                ),
            )
        )
    return found


def gun_change_candidates(store):
    history = getattr(store, 'history', None)
    if history is None:
        return _voltage_candidates(store)
    from domain.gun_records import gun_records
    # Only the old CSV lacks PLC identity. Live history uses its direct records.
    found = _voltage_candidates(store.archive)
    for record in reversed(gun_records(history, limit=100)['records']):
        at = pd.Timestamp(record['observed_at']).tz_localize(None)
        found.append(dict(date=at.date().isoformat(), before_end=iso(at), after_start=iso(at),
                          source='plc', strength='plc', record=record,
                          voltage_before=None, voltage_after=None, step_volts=None, current=None,
                          link=dict(start=iso(at-pd.Timedelta(minutes=15)),end=iso(at+pd.Timedelta(hours=1)),
                                    fields=['Voltage','Current'])))
    return found


METHOD = (
    "换枪候选：同一电流设定下，两段带电运行之间稳态电压持续下台阶"
    f"（后段开头比前段末尾低 ≥{-STEP_VOLTS} V，且后续运行仍低）。"
    "喷枪使用中电压通常逐渐升高、新枪偏低，这是启发式推断，需人工确认。"
)
STRENGTH = dict(clear="明显", moderate="中等", plc="PLC枪号变化")


def gun_usage_periods(store):
    """Use between inferred gun changes: energized hours and steady-voltage drift.

    The boundaries are the heuristic candidates above, so each period inherits
    their uncertainty. Energized hours describe past use, never a remaining life.
    """
    runs = _runs(store, store.manifest["fingerprint"])
    changes = gun_change_candidates(store)
    first, last = pd.Timestamp(store.manifest["start"]), pd.Timestamp(store.manifest["end"])
    second = pd.Timedelta(seconds=1)
    bounds = [first] + [pd.Timestamp(c["after_start"]) for c in changes] + [last + second]
    energized = store.times("energized")
    periods = []
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        seconds = int(np.searchsorted(energized, b.value) - np.searchsorted(energized, a.value))
        inside = [r for r in runs if a <= r["start"] < b]
        period = dict(
            start=iso(a),
            end=iso(b - second),
            starts_with="数据起点"
            if i == 0
            else ('PLC枪号切换（机械更换时间未确认）' if changes[i-1].get('source')=='plc'
                  else f"疑似换枪（{STRENGTH[changes[i - 1]['strength']]}）"),
            energized_hours=round(seconds / 3600, 1),
            steady_runs=len(inside),
        )
        if inside:
            period["Voltage"] = dict(
                first_steady=round(inside[0]["head"], 1),
                last_steady=round(inside[-1]["tail"], 1),
                change=round(inside[-1]["tail"] - inside[0]["head"], 1),
            )
            period["Current"] = dict(
                typical_set_point=round(float(np.median([r["current"] for r in inside])))
            )
        periods.append(period)
    return periods


@lru_cache(maxsize=4)
def _briefing(store, fingerprint):
    overview = store.overview()
    latest = [d for d in overview["days"] if d["rows"]][-1]["date"]
    return dict(
        data_end=overview["end"],
        **day_report(store, latest),
        link=dict(
            start=f"{latest}T00:00:00",
            end=f"{latest}T23:59:59",
            fields=["Voltage", "Current", "Power"],
        ),
        gun_changes=gun_change_candidates(store),
        method=('现场优先使用PLC枪号变化、点火计数和运行时长记录；时间为接收时间，机械更换时间须人工确认。旧CSV才使用电压推断。'
                if getattr(store,'history',None) is not None else METHOD),
    )


def briefing(store):
    return _briefing(store, store.manifest["fingerprint"])
