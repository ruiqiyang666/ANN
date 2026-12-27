"""Live ingestion and heartbeat endpoints with shared lifecycle state."""

import torch  # noqa: F401 -- initialize native libraries before NumPy/PyArrow
import pandas as pd
from fastapi import HTTPException, Request
from inference.stream import LivePredictor
from inference.history import HistoryState


def register_live_routes(app, runtime):

    state, neural, model, predict = runtime.state, runtime.neural, runtime.model, runtime.predict

    @app.post("/api/live")
    async def live_record(request: Request):
        record = await request.json()
        if not isinstance(record, dict):
            raise HTTPException(422, "需要单条JSON记录")
        with state["lock"]:
            if state["live"] is None:
                state["live"] = LivePredictor(model())
            result = state["live"].push(record)
            accepted = (
                bool(state["live"].buffer)
                and state["live"].buffer[-1]["seq"] == record.get("seq")
                and result["status"]
                not in ["late_or_duplicate", "retired_gun", "invalid_input", "invalid_metadata"]
            )
            if accepted:
                if len(state["live"].buffer) == 1 or state["history"] is None:
                    state["history"] = HistoryState()
                    state["history_complete"] = record.get("lifecycle_start") is True
                history = state["history"].step(state["live"].buffer[-1])
            elif not state["live"].buffer:
                state["history"] = None
                state["history_complete"] = False
            if result.get("outputs") is not None and neural.ready():
                frame = pd.DataFrame(state["live"].buffer)
                if state["history_complete"]:
                    frame.attrs["lifetime_history"] = history
                return predict(frame)
            return result

    @app.post("/api/heartbeat")
    async def heartbeat(request: Request):
        record = await request.json()
        if state["live"] is None:
            return {"status": "empty", "outputs": None}
        try:
            with state["lock"]:
                return state["live"].heartbeat(record["now"])
        except (KeyError, ValueError, TypeError):
            raise HTTPException(422, "now必须是带时区的时间")
