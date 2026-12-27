from v7 import *
from oof_util import cut
for ch in CH:
    b=design(TRAIN,ch)
    r=b[2];res={}
    for c in TRAIN:
        m=r.cycle_id.eq(c).to_numpy()
        tr=cut(b,~m);a,s,_=cut(b,m)
        for view,k in [('full','hist')]:
            # Same settings as in the full fit
            out=tree(tr,ch,k,view)
            pred=np.column_stack(predict(out,a,s))
            res.setdefault(k+'_'+view,np.zeros((len(m),2)))[m]=pred
        print(ch,c,flush=True)
    np.savez_compressed(O/(ch+'_oof4.npz'),**res)

