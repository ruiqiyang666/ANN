"""Read-only adapter for the on-site Plasma2 collector."""

import json
import math
import urllib.request
from datetime import datetime, timezone

from domain.real_contract import REAL_FIELDS

ENDPOINT = "http://127.0.0.1:8765/api/tags"
PREFIX = "HA.Booth2.Plasma2."
ALIASES = {
    "AirJet": "AirJe",
    "Cooling_water_inlet_temp.": "Cooling_water_inlet_temp",
    "Cooling_water_outlet_temp.": "Cooling_water_outlet_temp",
    "Press._Hopper_1": "Press_Hopper_1",
    "Press._Hopper_2": "Press_Hopper_2",
}
MAX_BYTES = 256 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def read_tags():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(ENDPOINT, timeout=2) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError("Collector response is too large")
    return json.loads(body)


def timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


def snapshot(document, now):
    if not isinstance(document, dict) or not isinstance(document.get("tags"), list):
        raise ValueError("Invalid collector response")
    source = document.get("connection")
    if isinstance(source, dict):
        source = source.get("state") or source.get("status") or source.get("connection")
    stamp = timestamp(document.get("generated_at"))
    connected = source == "connected" and stamp is not None and -5 <= (now - stamp).total_seconds() <= 5
    tags = {}
    for tag in document["tags"]:
        if isinstance(tag, dict) and isinstance(tag.get("path"), str):
            path = tag["path"]
            if path in tags:
                raise ValueError("Duplicate collector path")
            tags[path] = tag
    values = []
    for field in REAL_FIELDS:
        key = field["key"]
        tag = tags.get(PREFIX + ALIASES.get(key, key), {})
        received = timestamp(tag.get("received_at"))
        value = tag.get("value")
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        good = tag.get("status") in ("StatusCode(value=0)", "StatusCode(Good)", "Good", 0)
        age = max(0, (now - received).total_seconds()) if received is not None else None
        values.append({
            **field,
            "value": value if numeric and good else None,
            "received_at": received.isoformat() if received else None,
            "age_seconds": round(age, 1) if age is not None else None,
            "quality": "good" if good and numeric else "bad" if tag else "missing",
        })
    gun = tags.get(PREFIX + "Gun_ID.DATA", {})
    gun_value = gun.get("value")
    gun_good = gun.get("status") in ("StatusCode(value=0)", "StatusCode(Good)", "Good", 0)
    counters = {}
    for key in ('Gun_Hours', 'Ingitions'):
        tag = tags.get(PREFIX + key, {})
        value = tag.get('value')
        good = tag.get('status') in ('StatusCode(value=0)', 'StatusCode(Good)', 'Good', 0)
        valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
        received = timestamp(tag.get('received_at'))
        counters[key] = dict(value=value if good and valid else None,
                             quality='good' if good and valid else 'bad' if tag else 'missing',
                             last_change=received.isoformat() if received else None)
    return {"source": "kepware", "connected": connected, "values": values,
            "gun_id": gun_value.strip() if gun_good and isinstance(gun_value, str) and gun_value.strip() else None,
            "gun_counters": counters,
            "generated_at": stamp.isoformat() if stamp else None}


def read_snapshot():
    now = datetime.now(timezone.utc)
    try:
        data = read_tags()
        now = datetime.now(timezone.utc)
        return snapshot(data, now)
    except (OSError, ValueError):
        return snapshot({"tags": []}, now)
