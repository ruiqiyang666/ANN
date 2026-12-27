from v7 import *
from sklearn.model_selection import LeaveOneGroupOut
def cut(b,mask):
    a,s,r=b
    return a[mask].reset_index(drop=True),s[mask],r[mask].reset_index(drop=True)
for ch in CH:
    b=design(TRAIN,ch)
    r=b[2];res={}
    for c in TRAIN:
        m=r.cycle_id.eq(c).to_numpy()
        tr=cut(b,~m);a,s,_=cut(b,m)
        for view,k in [('age','extra'),('lean','ridge'),('lean','extra'),('full','extra'),('full','ridge')]:
            out=tree(tr,ch,k,view)
            pred=np.column_stack(predict(out,a,s))
            res.setdefault(k+'_'+view,np.zeros((len(m),2)))[m]=pred
        print(ch,c,flush=True)
    np.savez_compressed(O/(ch+'_oof.npz'),**res)
    r.to_parquet(O/(ch+'_oof.parquet'),index=False)

