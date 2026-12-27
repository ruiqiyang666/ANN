"""Exercise the actual field preprocessing and frozen model against a known prefix."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import torch
import numpy as np
import pandas as pd

from inference.booth2_history import PreparedHistory

package=Path(sys.argv[1])
manifest=json.loads((package/"manifest.json").read_text("utf-8-sig"))
assert len(manifest["files"])==228
for row in manifest["files"]:
    assert hashlib.sha256((package/row["path"]).read_bytes()).hexdigest()==row["sha256"],row["path"]
expected=json.loads((package/"examples/board_default.json").read_bytes())
until=pd.Timestamp(expected["requested_as_of"])
sample=package/"sample_data"
filters=[("timestamp","<=",until.tz_localize(None))]
seconds=pd.read_parquet(sample/"context/seconds.parquet",filters=filters)
anchors=pd.read_parquet(sample/"replay/X_all_10s.parquet",filters=filters)
with tempfile.TemporaryDirectory() as scratch:
    pool=Path(scratch)
    service=PreparedHistory(package,pool)
    result=service.predict(seconds,expected["cycle_id"],until)
    board=result["booth2"]
    assert result["status"]=="ok" and board["data_mode"]=="external_inputs" and board["last_processing_at"]==expected["last_processing_at"]
    keys=["timestamp","cycle_id","segment_id"]
    x=pd.read_parquet(pool/"replay/X_all_10s.parquet")
    assert x[keys].equals(anchors[keys])
    fields=anchors.columns.difference(keys)
    np.testing.assert_allclose(x[fields],anchors[fields],equal_nan=True,atol=1e-5,rtol=1e-5)
    observed={}
    for channel in ("voltage","feed"):
        actual,reference=board[channel],expected[channel]
        assert abs(actual["predicted_remaining_min"]-reference["predicted_remaining_min"])<.001
        for key in ("model_id","first_alarm_at","alarm_triggered","notification_id","alarm_latched"):
            assert actual[key]==reference[key],(channel,key)
        assert abs(actual["predicted_alarm_offset_min"]-reference["predicted_alarm_offset_min"])<.001
        for key in ("suggested_notification_at","predicted_product_start"):
            assert abs((pd.Timestamp(actual[key])-pd.Timestamp(reference[key])).total_seconds())<.06
        for key in ("processing_eligible","published_failures","prediction_target","status"):
            assert actual[key]==reference[key]
        observed[channel]={"remaining_min":actual["predicted_remaining_min"],"model_id":actual["model_id"]}
    print(json.dumps({"passed":True,"files_verified":228,"external_prefix_parity":True,"seconds":len(seconds),
                      "notification_fields_verified":True,"anchors":len(anchors),"fields":len(fields),"channels":observed,"data_source":"bundled_L004_replay"}))
