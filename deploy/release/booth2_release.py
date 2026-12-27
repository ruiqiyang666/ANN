"""Check the existing Booth2 mount and the field selector."""
import json
from pathlib import Path
from zipfile import ZipFile

MOUNT = "/opt/phase2/booth2-20261211"

def run_check(run, installer, root, *, image=None, source=None, container=None):
    with ZipFile(installer) as package:
        program = package.read("booth2_check.py").decode("utf-8")
    if container:
        cmd = ["docker","exec","--workdir",root,container,"python"]
    else:
        cmd = ["docker","run","--rm","--network","none","--workdir",root,"--mount",
               f"type=bind,source={source},target={MOUNT},readonly","--entrypoint","python",image]
    report = json.loads(run(*cmd,"-B","-c",program,MOUNT))
    if not report.get("external_prefix_parity") or report.get("files_verified")!=228:
        raise ValueError("Booth2 external history preflight failed")
    return report


def prepare(run, installer, baseline, service, target, image, root):
    verify_mount(target, baseline)
    expected = (baseline / "booth2").resolve()
    mounts = [v for v in service["volumes"] if v.get("target") == MOUNT]
    if len(mounts) != 1 or mounts[0].get("type") != "bind" or not mounts[0].get("read_only") or Path(mounts[0]["source"]).resolve() != expected:
        raise ValueError("Existing Booth2 Compose mount differs")
    return run_check(run, installer, root, image=image, source=expected)


def verify_mount(container,state):
    mounts = [m for m in container["Mounts"] if m["Destination"]==MOUNT]
    if len(mounts)!=1 or mounts[0]["Type"]!="bind" or mounts[0]["RW"] or Path(mounts[0]["Source"]).resolve()!=(state/"booth2").resolve():
        raise ValueError("Booth2 research model mount differs")


def live(auth,base,password):
    http=auth.client()
    login=auth.request(http,"/api/auth/login",{"username":"developer","password":password})
    try:
        config=auth.request(http,"/api/simulation/config")
        selected=auth.request(http,"/api/real/field-snapshot?model=booth2_display")
        info=selected["inference"]
        base.require(config.get("booth2_display") is True and "booth2_display" in selected["available_models"]
                     and info["model_id"]=="booth2_display" and selected["model_id"]=="booth2_display",
                     "Research model is not selectable on the field API.")
        base.require(info["status"] not in ("error","model_unavailable","offline","stalled"),"Field integration is unavailable.")
        if info["status"]=="ok":
            result=info["booth2"]
            base.require(result["model_status"]=="research_display" and not result["acceptance_passed"]
                         and result["data_mode"]=="external_inputs" and not result["stale"],"Unexpected field result type.")
        result = info.get("booth2")
        if result:
            base.require(result.get("data_mode")=="external_inputs" and result.get("last_processing_at"), "Missing field processing context.")
            for channel in ("voltage","feed"):
                base.require(all(key in result[channel] for key in ("predicted_remaining_min","predicted_alarm_offset_min",
                             "suggested_notification_at","predicted_product_start","alarm_triggered","alarm_latched","notification_id",
                             "first_alarm_at","processing_eligible","published_failures","prediction_target")), "Incomplete Booth2 channel.")
        return {"has_processing_record":bool(result),"model_id":info["model_id"],"selectable":True,"status":info["status"],"at":selected.get("generated_at")}
    finally:
        auth.request(http,"/api/auth/logout",{},login["csrf"])
