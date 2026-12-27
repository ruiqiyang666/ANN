"""John's equipment context comes from the selected server session, never client readings."""

import re
from datetime import date

from fastapi import HTTPException

DEVICES = ("sim-spray-01", "spray-02", "spray-03", "spray-04")


def equipment_context(app, body):
    device = body.get("device_id")
    if device not in DEVICES:
        raise HTTPException(422, "未知设备")
    model = body.get("simulation_model", "active")
    if model not in ("active", "baseline"):
        raise HTTPException(422, "未知预测模型")
    context = {
        "equipment_id": device,
        "equipment_number": DEVICES.index(device) + 1,
        "data_source": "simulated" if device == DEVICES[0] else None,
        "data_state": "unavailable",
        "physical_equipment_binding": None,
    }
    context_id = {"data_source": "equipment", "device_id": device, "parameter_count": 0}
    session_id = body.get("session_id")
    if device == DEVICES[0] and session_id is not None:
        if not isinstance(session_id, str) or not re.fullmatch(r"[a-f0-9]{32}", session_id):
            raise HTTPException(422, "模拟会话格式不正确")
        current = app.state.simulation.current(session_id, model)
        instrument = current["instrument"]
        if instrument["seq"] != current["seq"]:
            raise HTTPException(409, "采样正在更新，请稍后重试")
        context.update(
            data_state="available",
            timestamp=current["timestamp"],
            seq=current["seq"],
            readings=instrument["inputs"],
            active_channels=instrument.get("active_channels", {}),
            predictions=current.get("outputs"),
            simulation_basis=current.get("simulation_basis"),
            prediction_ready=current.get("prediction_ready", False),
            window_features=current.get("features", []),
            model_input_count=21,
            display_reading_count=28,
        )
        if current.get("data_source") == "recorded_replay":
            # Recorded instrument rows scored by the real 28-input model: never "simulated".
            context.update(
                data_source="recorded_replay", model_input_count=28,
                replay_period=instrument.get("source", {}).get("label"),
                prediction_status=current.get("status"),
                prediction_note=current.get("reason") or None,
            )
        context_id.update(time=current["timestamp"], seq=current["seq"], parameter_count=28)
    plans = body.get("maintenance_plans", [])
    if not isinstance(plans, list) or len(plans) > 20:
        raise HTTPException(422, "最多附带20条维护计划")
    clean = []
    for plan in plans:
        if (
            not isinstance(plan, dict)
            or plan.get("deviceId") != device
            or plan.get("status") not in ("planned", "urgent", "complete", "cancelled")
            or not isinstance(plan.get("title"), str)
            or not 1 <= len(plan["title"].strip()) <= 120
            or not isinstance(plan.get("note", ""), str)
            or len(plan.get("note", "")) > 1000
        ):
            raise HTTPException(422, "维护计划格式不正确")
        try:
            date.fromisoformat(plan.get("date", ""))
        except (ValueError, TypeError):
            raise HTTPException(422, "维护日期无效")
        clean.append({key: plan.get(key, "") for key in ("title", "date", "status", "note")})
    context["user_entered_local_plans"] = clean
    context["plan_scope"] = "User-entered plans and completion marks; not verified maintenance evidence."
    return context, context_id
