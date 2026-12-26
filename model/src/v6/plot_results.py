"""Render the full historical replays and all 18 neural training curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLORS = {"forecast": "#176e72", "truth": "#344554", "bound": "#c18738", "alarm": "#b34937"}


def font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [next((n for n in ("Microsoft YaHei", "SimHei") if n in names),
                                        "DejaVu Sans")]


def style(ax):
    ax.grid(axis="y", color="#dce5ed", lw=.7)
    ax.spines[["right", "top"]].set_visible(False)


def trajectory(ax, points, event, title, legend=False):
    alarm = points.loc[points.alarm_triggered]
    exact = points.loc[points.status.eq(1)]
    bound = points.loc[points.status.eq(2)]
    ax.scatter(bound.timestamp, bound.minutes_to_event_lower_bound / 60, s=3, alpha=.5,
               color=COLORS["bound"], label="确认下界")
    ax.scatter(exact.timestamp, exact.minutes_to_event / 60, s=3, alpha=.55,
               color=COLORS["truth"], label="精确剩余时长")
    ax.scatter(points.timestamp, points.predicted_minutes_to_event / 60, s=4, alpha=.6,
               color=COLORS["forecast"], label="预测剩余时长")
    ax.scatter(alarm.timestamp, alarm.predicted_minutes_to_event / 60, marker="^", s=27, zorder=4,
               color=COLORS["alarm"], label="确认报警启动")
    if pd.notna(event):
        ax.axvline(event, color="#88939c", ls="--", lw=1, label="首件开工 T")
    ax.set_yscale("symlog", linthresh=.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("小时")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    style(ax)
    if legend:
        ax.legend(loc="upper center", fontsize=8, frameon=False, ncols=3)


def full_plot(out, role, winner):
    data = pd.read_parquet(out / f"{role}_predictions.parquet")
    clocks = pd.read_csv(out / f"{role}_main_alarm.csv", parse_dates=["event_at"]).set_index("cycle_id")
    n = len(clocks)
    ncols = 2 if n > 2 else 1
    fig, axes = plt.subplots(int(np.ceil(n / ncols)), ncols, figsize=(12, 3.2 * np.ceil(n / ncols)),
                             squeeze=False, layout="constrained")
    for i, ((cid, rows), ax) in enumerate(zip(data.groupby("cycle_id", sort=True), axes.flat)):
        c = clocks.loc[cid]
        trajectory(ax, rows, c.event_at, f"{cid}   {c.alarm_verdict}   预测范围 {c.min_forecast_h:.2f}–{c.max_forecast_h:.2f} h",
                   legend=i == 0)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(f"{winner} · {role} · 全部加工预测时点（北京时间）", fontsize=13)
    fig.savefig(out / f"{role}_trajectories.png", dpi=145)
    plt.close(fig)


def near_test(out, winner):
    data = pd.read_parquet(out / "test_predictions.parquet")
    case = pd.read_csv(out / "test_main_alarm.csv", parse_dates=["target_zero_at"]).set_index("cycle_id")
    fig, axes = plt.subplots(len(case), 1, figsize=(10, 3 * len(case)), squeeze=False, layout="constrained")
    for i, ((cid, rows), ax) in enumerate(zip(data.groupby("cycle_id", sort=True), axes[:, 0])):
        c = case.loc[cid]
        delta = (rows.timestamp - c.target_zero_at).dt.total_seconds() / 60
        view = rows.loc[delta.between(-90, 20)].copy()
        rel = delta.loc[view.index]
        alarm = view.alarm_triggered
        ax.plot([-90, 20], [90, -20], ls="--", lw=1.2, color=COLORS["truth"], label="真实有符号通知倒计时")
        ax.scatter(rel, view.notification_delta_minutes, color=COLORS["forecast"], s=8,
                   label="v6 有符号通知倒计时")
        ax.scatter(rel.loc[alarm], view.notification_delta_minutes.loc[alarm], color=COLORS["alarm"],
                   marker="^", s=38, label="确认报警")
        ax.axhline(0, color="#9eabb5", linewidth=.8)
        ax.axvline(0, color="#9eabb5", linewidth=.8)
        ax.set_xlim(-90, 20)
        ax.set_ylabel("倒计时（分钟）")
        ax.set_title(f"{cid}   {c.alarm_verdict}   目标零点 {c.target_zero_at:%m-%d %H:%M:%S}",
                     loc="left", fontsize=11)
        style(ax)
        if i == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("相对目标零点的分钟数")
    fig.suptitle(f"{winner} · 测试集通知时间回放")
    fig.savefig(out / "test_notification_zoom.png", dpi=158)
    plt.close(fig)


def training_curves(out):
    config = pd.read_csv(out / "neural_checkpoints.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True, layout="constrained")
    for (family, name), ax in zip([(f, s) for f in ("gru", "tcn") for s in ("compact", "long", "aft")],
                                  axes.flat):
        keys = config.loc[config.candidate.str.startswith(f"{family}_{name}_")]
        colors = ["#176e72", "#b34937", "#6366a0"]
        for color, key in zip(colors, keys.itertuples()):
            tbl = pd.read_csv(out / "candidates" / f"{key.candidate}_curve.csv")
            ax.plot(tbl.epoch, tbl.validation_log_mae, color=color, lw=1.4, label=f"验证 {key.seed}")
            ax.plot(tbl.epoch, tbl.train_exact_log_mae, color=color, lw=1.1, alpha=.48, ls="--")
            best = tbl.loc[tbl.epoch.eq(key.best_epoch)].iloc[0]
            ax.scatter(best.epoch, best.validation_log_mae, color=color, s=20)
        ax.set_title(f"{family.upper()} · {name}")
        ax.set_xlabel("轮次")
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("log1p(RUL / 60) MAE")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("18 个神经网络训练曲线 · 虚线为训练精确标签，圆点为冻结轮次")
    fig.savefig(out / "neural_training_curves.png", dpi=152)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    protocol = json.loads((args.out / "frozen.json").read_text("utf-8"))
    font()
    for role in ("train", "validation", "test", "latest_observation"):
        full_plot(args.out, role, protocol["winner"])
    near_test(args.out, protocol["winner"])
    training_curves(args.out)
