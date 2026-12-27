from adapt import *
def alternative(raw,m,a,ch):
    z=transform(m,a,ch,raw)
    if ch=='feed':return z
    state=z['state'];clock=raw['clock80']
    # Persistent low margin: shrink the role of typical gun age.
    low=np.clip((54.5-a.v.fillna(55).to_numpy())/.95,0,1)
    warm=np.clip(a.age.to_numpy(),0,1)
    factor=(low*warm)[:,None]
    z['persist']=clock+factor*(np.minimum(clock,state)-clock)
    z['persist'][:,1]=np.maximum(clock[:,1],state[:,1]*factor[:,0])
    # Conservative median of a usage clock, the local expert and a broad state model.
    z['median']=np.median([clock,raw['hybrid'],state],axis=0)
    return z
def follow(ch):
    b,r=get(ch,'oof');zz,v=get(ch,'validation')
    a=featurize(TRAIN,ch);av=featurize(VAL,ch)
    outs={};model=joblib.load(W/(ch+'_explore.joblib'))
    for c in TRAIN:
        m=r.cycle_id.eq(c).to_numpy()
        ref={k:z[m] for k,z in b.items()}
        tmp=alternative({**ref,'gru5':ref['ridge_full']},robust_fit(a[~m],r[~m],ch),a[m],ch)
        for key,z in tmp.items():
            if key not in ('state','persist','median','usage'):continue
            outs.setdefault(key,np.zeros((len(r),2)))[m]=z
    val=alternative(zz,model,av,ch)
    rows=[]
    for part,split,scores in [('loo',r,outs),('validation',v,val)]:
        for name in outs:
            tab,_=by_cycle(ch,split,scores[name],0)
            tab['part']=part;tab['name']=name;rows.append(tab)
    t=pd.concat(rows)
    t.to_csv(O/'v71_dev.csv',index=False)
    print(t.groupby(['part','name'])[['mae','near','ap','fpr','recall']].mean().round(2))
    print(t.query('part=="validation"')[['cycle','name','lead','first']].round(2))
if __name__=='__main__':follow('voltage')

