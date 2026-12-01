import json,numpy as np,pandas as pd
np.random.seed(7)
meta=json.load(open('weights/meta.json'));FEAT=meta['feat'];RESP=meta['resp']
xm=np.array(meta['x_mean']);xs=np.array(meta['x_scale']);ym=np.array(meta['y_mean']);ysc=np.array(meta['y_scale'])
W=[np.loadtxt(f'weights/W{i}.csv',delimiter=',') for i in range(1,5)]
b=[np.loadtxt(f'weights/b{i}.csv',delimiter=',') for i in range(1,5)]
def fwd(X):
    h=(X-xm)/xs
    for i in range(3): h=np.maximum(h@W[i]+b[i],0)
    return (h@W[3]+b[3])*ysc+ym
df=pd.read_csv('model_data_big.csv')
CONT=['gdd_cum','tmean','tmax','tmin','rad_dif','precip','fsmc','swc']
cities=sorted(df['county'].unique())
df['cycle']=df['county'].astype(str)+'|'+df['year'].astype(str)
def design(d):
    cols=[d[c].values.astype(float) for c in CONT]
    for c in cities: cols.append((d['county']==c).astype(float).values)
    return np.column_stack(cols)
X=design(df);Y=df[['stem','leaf','grain']].values.astype(float)
groups={c:[FEAT.index(c)] for c in CONT}; groups['site']=[FEAT.index(f'c_{c}') for c in cities]
VARS=CONT+['site']
pretty={'gdd_cum':'thermal time','tmean':'Tmean','tmax':'Tmax','tmin':'Tmin','rad_dif':'radiation',
        'precip':'precip','fsmc':'soil moist. factor','swc':'soil water','site':'site'}
def imp_on(idx_rows, nperm=4):
    Xs=X[idx_rows];Ys=Y[idx_rows]
    base=np.mean((fwd(Xs)-Ys)**2,axis=0)
    out=np.zeros((len(VARS),3))
    for vi,v in enumerate(VARS):
        ids=groups[v];acc=np.zeros(3)
        for _ in range(nperm):
            Xp=Xs.copy();perm=np.random.permutation(len(Xs));Xp[:,ids]=Xs[perm][:,ids]
            acc+=np.mean((fwd(Xp)-Ys)**2,axis=0)-base
        out[vi]=acc/nperm
    return np.clip(out,0,None)
# cycle-block bootstrap
cyc=df['cycle'].values; ucyc=np.unique(cyc)
idx_by_cycle={c:np.where(cyc==c)[0] for c in ucyc}
B=150
boot=np.zeros((B,len(VARS),3))
for bi in range(B):
    samp=np.random.choice(ucyc,size=len(ucyc),replace=True)
    rows=np.concatenate([idx_by_cycle[c] for c in samp])
    boot[bi]=imp_on(rows)
    if (bi+1)%30==0: print("boot",bi+1,flush=True)
lo=np.percentile(boot,2.5,axis=0);hi=np.percentile(boot,97.5,axis=0);med=np.percentile(boot,50,axis=0)
labels=[pretty[v] for v in VARS]
json.dump({'labels':labels,'resp':RESP,'median':med.tolist(),'lo':lo.tolist(),'hi':hi.tolist()},
          open('imp_ci.json','w'),indent=2)
print("labels",labels)
for k,r in enumerate(RESP):
    o=np.argsort(-med[:,k])
    print(f"\n{r}:")
    for i in o[:6]:
        print(f"  {labels[i]:18s} {med[i,k]:.3f}  [{lo[i,k]:.3f}, {hi[i,k]:.3f}]")
print("SAVED imp_ci.json")
