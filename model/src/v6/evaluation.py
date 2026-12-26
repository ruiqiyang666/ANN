"""Calendar-time scoring, right-censor audits, and chronological alarm replay."""
import numpy as np
import pandas as pd

from data import KEYS, LEAD, v5
from models import BANDS, balanced, band_index, encode_target

ON_TIME_MAX = 30.
FAR = 120.
CONFIRM = 3
MAX_STEP = 40


def replay(y, prediction, powered=None):
    if len(y) != len(prediction) or not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError("Expected finite nonnegative minutes for every decision")
    rows = y.copy()
    rows["predicted_minutes_to_event"] = prediction
    # Out-of-distribution predictions can exceed nanosecond timestamp capacity.
    # Keep their raw duration for scoring and mark only the calendar fields.
    limit = (pd.Timestamp.max - rows.timestamp).dt.total_seconds().to_numpy() / 60.
    valid_at = prediction < limit - .001
    rows["event_at_representable"] = valid_at
    rows["predicted_event_at"] = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]")
    rows.loc[valid_at, "predicted_event_at"] = (
        rows.loc[valid_at, "timestamp"] + pd.to_timedelta(prediction[valid_at], unit="min")
    )
    rows["suggested_notification_at"] = rows.predicted_event_at - pd.Timedelta(minutes=LEAD)
    rows["notification_delta_minutes"] = prediction - LEAD
    rows["display_countdown_minutes"] = np.maximum(0., rows.notification_delta_minutes)
    rows["predicted_observed_power_minutes"] = np.nan if powered is None else powered
    rows["at_zero"] = rows.notification_delta_minutes.le(0.)
    rows["alarm_active"] = False
    rows["alarm_triggered"] = False
    for _, group in rows.groupby("cycle_id", sort=False):
        times = v5.seconds(group.timestamp)
        seg = group.segment_id.to_numpy()
        reset = np.r_[True, (np.diff(times) > MAX_STEP) | (seg[1:] != seg[:-1])]
        zero = group.at_zero.to_numpy()
        last_rest = np.maximum.accumulate(np.where(reset | ~zero, np.arange(len(group)), -1))
        # On a new segment the first due row counts as one.
        run = np.where(zero, np.arange(len(group)) - last_rest + zero[np.maximum(last_rest, 0)], 0)
        rows.loc[group.index, "alarm_active"] = run >= CONFIRM
        rows.loc[group.index, "alarm_triggered"] = run == CONFIRM
    return rows


def duration_stats(frame, true, pred):
    values = frame[true].to_numpy()
    estimates = frame[pred].to_numpy()
    err = np.abs(estimates - values)
    scale = np.abs(estimates) + np.abs(values)
    return dict(samples=len(frame), mae_minutes=err.mean(), median_ae_minutes=np.median(err),
                signed_bias_minutes=(estimates - values).mean(),
                smape_percent=200. * np.divide(err, scale, out=np.zeros(len(frame)), where=scale > 0).mean())


def error_tables(rows, true="minutes_to_event", pred="predicted_minutes_to_event", bands=True):
    known = rows.loc[rows.status.eq(1) & rows[true].notna() & rows[pred].notna()].copy()
    known["band"] = np.asarray(BANDS)[band_index(known.minutes_to_event)]
    details = []
    for cycle, group in known.groupby("cycle_id", sort=False):
        details.append(dict(cycle_id=cycle, band="all", **duration_stats(group, true, pred)))
        if bands:
            for band, section in group.groupby("band", sort=False):
                details.append(dict(cycle_id=cycle, band=band, **duration_stats(section, true, pred)))
    columns = ["samples", "mae_minutes", "median_ae_minutes", "signed_bias_minutes", "smape_percent"]
    detail = pd.DataFrame(details, columns=["cycle_id", "band", *columns])
    totals = []
    for band in ["all", *(BANDS if bands else [])]:
        item = detail.loc[detail.band.eq(band)]
        totals.append(dict(band=band, cycles=len(item), samples=int(item.samples.sum()),
                           **{m: item[m].mean() for m in columns if m != "samples"}))
    return pd.DataFrame(totals), detail


def event_table(rows, events):
    summaries = []
    for cid, group in rows.groupby("cycle_id", sort=False):
        known_event = cid in events.index
        event = events.at[cid, "event_at"] if known_event else pd.NaT
        target_zero = event - pd.Timedelta(minutes=LEAD)
        zeros = group.loc[group.at_zero]
        alerts = group.loc[group.alarm_triggered]
        zero, alert = [subset.timestamp.min() for subset in (zeros, alerts)]
        lead = (event - alert).total_seconds() / 60.
        zero_lead = (event - zero).total_seconds() / 60.
        exact = group.status.eq(1)
        censored = group.status.eq(2)
        cutoff = group.minutes_to_event.where(exact, group.minutes_to_event_lower_bound.where(censored))
        known_far, known_outside = cutoff.gt(FAR), cutoff.gt(ON_TIME_MAX)
        verdict = "observation_only"
        if known_event:
            verdict = ("missed" if pd.isna(alert) else "early" if lead > ON_TIME_MAX
                       else "late" if lead < LEAD else "on_time")
        summaries.append(dict(
            cycle_id=cid, decisions=len(group), scored_exact=int(exact.sum()), lower_rows=int(censored.sum()),
            event_at=event, target_zero_at=target_zero, first_zero_at=zero,
            first_zero_relative_to_target_minutes=LEAD - zero_lead, first_confirmed_alarm_at=alert,
            alarm_lead_minutes=lead, alarm_relative_to_target_minutes=LEAD - lead, alarm_verdict=verdict,
            first_alarm_status=int(alerts.status.iloc[0]) if len(alerts) else None,
            have_exact_window=int((exact & group.minutes_to_event.between(LEAD, ON_TIME_MAX)).sum()),
            alarm_episodes=len(alerts), zero_rows=len(zeros), far_gt_2h_rows=int(known_far.sum()),
            far_gt_2h_alarm_episodes=int((group.alarm_triggered & known_far).sum()),
            far_gt_2h_alarm_active_rows=int((group.alarm_active & known_far).sum()),
            far_gt_2h_zero_rows=int((group.at_zero & known_far).sum()),
            too_early_proven_alarm_episodes=int((group.alarm_triggered & known_outside).sum()),
            alarm_rows_with_unknown_remaining=int((group.alarm_triggered & cutoff.isna()).sum()),
            unrepresentable_forecast_dates=int((~group.event_at_representable).sum()),
            violated_lower_rows=int((censored & group.predicted_minutes_to_event.lt(cutoff)).sum()),
            max_forecast_h=group.predicted_minutes_to_event.max() / 60.,
            min_forecast_h=group.predicted_minutes_to_event.min() / 60.,
        ))
    return pd.DataFrame(summaries)


def ranking(rows, events):
    eq = rows.status.eq(1)
    idx = np.flatnonzero(eq.to_numpy())
    truth = rows.minutes_to_event.to_numpy()[idx]
    raw = rows.predicted_minutes_to_event.to_numpy()[idx]
    w = balanced(rows, idx, truth)
    log_mae = float(np.dot(np.abs(encode_target(raw) - encode_target(truth)), w))
    timing = event_table(rows, events)
    lead = timing.alarm_lead_minutes.to_numpy()
    zero_lead = LEAD - timing.first_zero_relative_to_target_minutes.to_numpy()
    cost = np.where(np.isfinite(lead), .07 * np.log1p(np.abs(lead - LEAD)), 0.)
    cost += np.where(np.isfinite(lead), .75 * np.log1p(np.maximum(LEAD - lead, 0.) / 10.), 1.35)
    cost += np.where(np.isfinite(zero_lead), .35 * np.log1p(np.maximum(zero_lead - ON_TIME_MAX, 0.) / 35.), 0.)
    return dict(log_mae=log_mae, timing_penalty=float(cost.mean()), score=float(log_mae + cost.mean()))


def summary(rows, events):
    overall, cycles = error_tables(rows)
    alert = event_table(rows, events)
    all_rows = overall.loc[overall.band.eq("all")].iloc[0]
    near = rows.loc[rows.status.eq(1) & rows.minutes_to_event.le(60)].copy()
    near_err = (near.display_countdown_minutes - near.countdown_minutes).abs().groupby(near.cycle_id).mean().mean()
    exact = rows.loc[rows.status.eq(1)].copy()
    signed_error = (exact.notification_delta_minutes - (exact.minutes_to_event - LEAD)).abs()
    near_signed = signed_error.loc[exact.minutes_to_event.le(60)].groupby(exact.cycle_id).mean().mean()
    values = dict(
        exact_cycles=int(all_rows.cycles), exact_samples=int(all_rows.samples),
        macro_mae_hours=float(all_rows.mae_minutes / 60),
        macro_median_ae_hours=float(all_rows.median_ae_minutes / 60),
        macro_smape_percent=float(all_rows.smape_percent),
        last_60_display_mae_minutes=float(near_err),
        last_60_signed_notification_mae_minutes=float(near_signed),
        on_time=int(alert.alarm_verdict.eq("on_time").sum()), early=int(alert.alarm_verdict.eq("early").sum()),
        late=int(alert.alarm_verdict.eq("late").sum()), missed=int(alert.alarm_verdict.eq("missed").sum()),
        far_alarm_episodes=int(alert.far_gt_2h_alarm_episodes.sum()),
        far_zero_rows=int(alert.far_gt_2h_zero_rows.sum()), max_forecast_h=float(alert.max_forecast_h.max()),
        violated_lower_rows=int(alert.violated_lower_rows.sum()),
        **ranking(rows, events),
    )
    return values, overall, cycles, alert
