"""On-demand research inference, independent of the company collector thread."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
import logging
import multiprocessing
import os
from pathlib import Path
import threading
import time

from inference.model_interface import (
    BEIJING_TZ,
    IsolatedPredictorRunner,
    UnconfiguredPredictor,
    load_predictor,
)

MODEL_ID = "booth2_display"
PAUSED_REFRESH_SECONDS = 60
REASONS = {
    "offline":"现场采集未连接", "stalled":"采样已停止更新", "unpowered":"设备未带电",
    "waiting_samples":"等待有效电流、功率和转台读数", "idle":"等待连续加工的十秒决策点",
    "waiting_history":"正在从现场采集档案准备本周期历史", "history_delayed":"现场历史尚未同步到当前时刻",
    "waiting_cycle":"等待可核对的喷枪登记与工时归零记录", "model_unavailable":"研究模型或现场历史索引尚未接入",
    "paused_stale":"最近加工预测已超过 30 秒", "error":"研究推理失败，稍后重试", "ok":"研究展示",
}


def _evaluate(*args):
    import torch
    from inference.booth2_history import predict_field
    return predict_field(*args)


def state(status, model_id=MODEL_ID, **more):
    return dict(model_id=model_id, status=status, reason=REASONS[status], outputs=None, neural=None, features=[], **more)


class Booth2Live:
    def __init__(self, index):
        self.index = index
        self.package = Path(os.getenv("PHASE2_BOOTH2_PACKAGE") or "/opt/phase2/booth2-20261211")
        adapter_spec = (os.getenv("PHASE2_MODEL_ADAPTER") or "").strip()
        adapter = load_predictor(adapter_spec) if adapter_spec else None
        if isinstance(adapter, UnconfiguredPredictor):
            adapter = None
        self.adapter = adapter
        self.adapter_runner = IsolatedPredictorRunner(adapter) if adapter is not None else None
        self.alt_adapters = {}
        self.alt_runners = {}
        if getattr(adapter, "model_name", "") == "PlasmaSurvNet v2.0":
            try:
                from inference.plasmasurvnet_adapter import PlasmaSurvNetV1Predictor

                v1 = PlasmaSurvNetV1Predictor()
                self.alt_adapters["plasmasurvnet_v1"] = v1
                self.alt_runners["plasmasurvnet_v1"] = IsolatedPredictorRunner(v1)
            except Exception:
                logging.getLogger(__name__).debug("Optional PlasmaSurvNet v1.0 weights not mounted")
        self.enabled = self.adapter_runner is not None or (self.package / "delivery_config.json").is_file()
        self.lock = threading.Lock()
        self.executor = self.future = self.key = self.last = None
        self.retry = 0
        self.generation = 0
        self.paused = False
        self.last_request = None

    def close(self):
        with self.lock:
            if self.executor:
                self.executor.shutdown(wait=False,cancel_futures=True)
            self.executor = None
        if self.adapter_runner is not None:
            self.adapter_runner.close()
        for runner in self.alt_runners.values():
            runner.close()

    def current(self, sample, healthy, model=MODEL_ID):
        fields = {v["key"]:v.get("value") for v in sample.get("values",[]) if v.get("quality")=="good"}
        gun = sample.get("gun_id")
        status = None
        if not healthy or not sample.get("connected"):
            status = "stalled" if not healthy else "offline"
        elif self.adapter_runner is not None:
            if fields.get("Current") is None or fields.get("Power") is None:
                return state("waiting_samples", model_id=model)
            if fields["Current"] <= 100 or fields["Power"] <= 5:
                return state("unpowered", model_id=model)
            runner = self.alt_runners.get(model, self.adapter_runner)
            now_dt = datetime.now(BEIJING_TZ).replace(microsecond=0)
            rows = sample.get("window", {}).get("rows") or []
            res = runner.evaluate(
                cycle_id=str(gun or "live-cycle"),
                as_of=now_dt,
                recent_rows=rows,
            )
            if isinstance(res, dict):
                res = dict(res)
                res["model_id"] = model
                if res.get("status") == "ok":
                    board = res.get("booth2") or {}
                    v_min = (board.get("voltage") or {}).get("predicted_remaining_min")
                    f_min = (board.get("feed") or {}).get("predicted_remaining_min")
                    out = dict(res.get("outputs") or {})
                    if isinstance(v_min, (int, float)):
                        out.setdefault("rul_hours", round(float(v_min) / 60.0, 2))
                        out.setdefault("voltage_remaining_min", float(v_min))
                    if isinstance(f_min, (int, float)):
                        out.setdefault("feed_remaining_min", float(f_min))
                    res["outputs"] = out
                    res.setdefault("timestamp", now_dt.isoformat())
            return res
        elif not self.enabled or self.index is None:
            status = "model_unavailable"
        elif fields.get("Current") is None or fields.get("Power") is None:
            status = "waiting_samples"
        elif fields["Current"]<=100 or fields["Power"]<=5:
            status = "unpowered"
        elif not gun:
            status = "waiting_cycle"
        elif fields.get("Station_1") is None and fields.get("Station_2") is None:
            status = "waiting_samples"
        elif max(abs(fields.get(k) or 0) for k in ("Station_1","Station_2"))<=50:
            status = "idle"
        paused = status in ("unpowered", "idle")
        key = gun if paused or status is None else None
        with self.lock:
            now = time.time()
            # A registration may have changed and returned to the same gun name between visits.
            recheck = self.last_request is not None and not 0 <= now - self.last_request <= PAUSED_REFRESH_SECONDS
            self.last_request = now
            if key != self.key or recheck:
                self.generation += 1
                self.key, self.last, self.retry = key, None, 0
            if not key:
                return state(status or "waiting_cycle")
            if paused != self.paused:
                self.retry = 0
                self.paused = paused
            if self.future is not None and self.future.done():
                try:
                    answer = self.future.result()
                    if self.submitted == self.generation:
                        self.last = answer
                except Exception as exc:
                    logging.getLogger(__name__).exception("Booth2 archival inference failed")
                    if self.submitted == self.generation:
                        self.last = {"status":"error"}
                    if isinstance(exc,BrokenProcessPool):
                        self.executor.shutdown(wait=False,cancel_futures=True)
                        self.executor = None
                self.future = None
            if self.future is None and now>=self.retry:
                if self.executor is None:
                    self.executor = ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context("spawn"))
                self.submitted = self.generation
                self.future = self.executor.submit(_evaluate,str(self.package),str(self.index.path),self.index.archive_key,gun,int(now*1000))
                interval = PAUSED_REFRESH_SECONDS if paused else 10
                self.retry = (int(now) // interval + 1) * interval + 0.5
            answer = dict(self.last or {"status":"waiting_history"})
            board = answer.get("booth2")
            if board:
                observed = datetime.fromisoformat(board["last_processing_at"])
                age = round(now - observed.timestamp(), 3)
                if age < 0:
                    return state("waiting_history")
                # Keep the original decision and alarm identity. Only its display age advances.
                stale = age > 30
                if age != board["data_age_seconds"] or stale != board["stale"]:
                    board = dict(board, requested_as_of=datetime.fromtimestamp(now, observed.tzinfo).isoformat(),
                                 data_age_seconds=age, stale=stale)
                    if stale:
                        for channel in ("voltage", "feed"):
                            board[channel] = dict(board[channel], status="paused_stale")
                    answer["booth2"] = board
                if stale:
                    answer["status"] = "paused_stale"
            if paused:
                answer["history_status"] = answer["status"]
                answer["status"] = status
            return state(**answer)
