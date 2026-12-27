from v7 import *
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
cfg=dict(protocol='V7-7/2/3-work-150',train=TRAIN,validation=VAL,test=TEST,
    voltage=dict(model='hybrid',floor=0.,compare=['extra_age','ridge_full','gru5','trf5','clock80','hybrid']),
    feed=dict(model='stabilized',floor=.05,compare=['extra_age','ridge_full','gru5','trf5','hist_full','stabilized']),
    target='nearest future product start. primary: first alert, first eligible event, no automatic repeats',
    confirmation='trailing 9 median, 3 consecutive <=150 with score>=floor, restart gap >60s or segment change',
    window=[120,180],dataset_sha256=sha(DATA/'SHA256SUMS.txt'),
    hashes={f.relative_to(ROOT).as_posix():sha(f) for f in [*SRC.glob('*.py'),*W.glob('*.joblib')]})
f=W/'selected.json'
if f.exists(): raise FileExistsError(f)
f.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),'utf8')
print(sha(f))

