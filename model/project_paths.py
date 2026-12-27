from pathlib import Path
import os
MODEL_ROOT=Path(__file__).resolve().parent
def paths():
    raw=os.getenv('QIANGSHENG_DATA_ROOT')
    snap=os.getenv('BOOTH2_SNAPSHOT')
    return dict(data_root=Path(raw) if raw else None,snapshot=Path(snap) if snap else None)
