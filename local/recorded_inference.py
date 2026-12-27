"""Replay recorded seconds through the existing company inference implementation.

The clock is historical. Features, product completion rules, weights and neural
activations come from the company implementation, not the Ricky research model.
"""
import numpy as np
import pandas as pd
from collections import deque
from api.field_inference import LiveInference, waiting, MIN_WINDOW, MAX_AGE_SECONDS


class ReplayWindow(deque):
    """List-compatible operations used by LiveInference, without costly front shifts."""
    def pop(self, index=-1):
        if index == 0:
            return self.popleft()
        if index != -1:
            raise IndexError(index)
        return super().pop()

    def __getitem__(self, index):
        return list(self)[index] if isinstance(index, slice) else super().__getitem__(index)


class RecordedInference:
    def __init__(self, service, seconds):
        self.engine = LiveInference(service)
        self.seconds = seconds
        self.times = seconds.timestamp.dt.tz_localize('Asia/Shanghai').astype('int64').to_numpy() // 10**9
        self.raw = seconds[self.engine.fields].to_numpy(dtype='float32')
        self.valid = np.isfinite(self.raw)
        self.segments = seconds.segment_id.to_numpy()
        self.segment = None

    def advance(self, now):
        stamp = int(pd.Timestamp(now).tz_localize('Asia/Shanghai').timestamp())
        cutoff = stamp - 2  # Same finalize lag as the company observer.
        end = int(np.searchsorted(self.times, cutoff, side='right'))
        if end == 0:
            return waiting('warming_up', '正在积累连续采样', MIN_WINDOW)
        segment = self.segments[end - 1]
        engine = self.engine
        if engine.finalized is None or cutoff < engine.finalized or segment != self.segment:
            engine.reset()
            engine.rows=ReplayWindow();engine.times=ReplayWindow();engine.operations=ReplayWindow()
            self.segment = segment
            # Hydrate genuine prior observations; no future records or target columns.
            start = int(np.flatnonzero(self.segments[:end] == segment)[0])
            engine.finalized = int(self.times[start]) - 1
        else:
            start = int(np.searchsorted(self.times, engine.finalized, side='right'))
        for first in range(start, end, 600):
            stop = min(first + 600, end)
            for i in range(first, stop):
                second = int(self.times[i])
                engine.pending[second] = {int(j): (second, float(self.raw[i,j])) for j in np.flatnonzero(self.valid[i])}
            engine._finish_through(int(self.times[stop - 1]))
        engine._finish_through(cutoff)
        current_index = int(np.searchsorted(self.times, stamp, side='right')) - 1
        current = self.raw[current_index]
        if stamp - self.times[current_index] >= 2:
            engine.cached = None
            return waiting('waiting_samples', '历史数据断档，等待连续有效读数')
        if not np.isfinite(current[[4, 5]]).all():
            engine.cached = None
            return waiting('waiting_samples', '等待有效的电流与功率读数')
        if current[4] <= 100 or current[5] <= 5:
            engine.cached = None
            return waiting('unpowered', '设备未带电')
        if len(engine.rows) < MIN_WINDOW:
            return waiting('warming_up', '正在积累连续采样', MIN_WINDOW - len(engine.rows))
        for pos in range(len(engine.rows) - 1, max(len(engine.rows) - 4, MIN_WINDOW - 2), -1):
            at, row = engine.times[pos], engine.rows[pos]
            if at % 2 or stamp - at > MAX_AGE_SECONDS:
                continue
            if row[4] > 100 and row[5] > 5:
                return engine._predict(pos, at)
        return waiting('waiting_samples', '等待同一秒内有效的电流与功率采样')
