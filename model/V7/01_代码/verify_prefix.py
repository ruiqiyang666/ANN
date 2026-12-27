from monitor import *
from predict7 import run
cfg=json.loads((W/'selected.json').read_text('utf8'))
for f,k in cfg['hashes'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==k,f
base=pd.read_parquet(O/'test_predictions.parquet')
alt=pd.read_parquet(O/'v71_points.parquet')
for c in TEST:
    x,p=files(DATA/c)
    # Replay several prefixes; future results and future decisions are not available here.
    for n in [17,len(x)//2,len(x)]:
        xx,pp=files(DATA/c,x.timestamp.iloc[n-1])
        for fun,truth in [(lambda a,b:run(a,b,cfg),base),(run71,alt)]:
            z=fun(xx,pp)
            for ch in CH:
                row=truth[(truth.cycle_id==c)&(truth.channel==ch)].iloc[:n]
                np.testing.assert_allclose(row.forecast_min,z[ch+'_work_min'],atol=1e-5)
                np.testing.assert_array_equal(row.confirmed,z[ch+'_confirmed'])
    print(c,'prefixes match',flush=True)

