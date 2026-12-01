import json, numpy as np, pandas as pd
np.random.seed(7)
meta=json.load(open('weights/meta.json'))
FEAT=meta['feat']; RESP=meta['resp']
xm=np.array(meta['x_mean']); xs=np.array(meta['x_scale'])
ym=np.array(meta['y_mean']); ysc=np.array(meta['y_scale'])
W=[np.loadtxt(f'weights/W{i}.csv',delimiter=',') for i in range(1,5)]
b=[np.loadtxt(f'weights/b{i}.csv',delimiter=',') for i in range(1,5)]
def fwd(X):
    h=(X-xm)/xs
    for i in range(3): h=np.maximum(h@W[i]+b[i],0)
    o=h@W[3]+b[3]
    return o*ysc+ym
df=pd.read_csv('model_data_big.csv')
CONT=['gdd_cum','tmean','tmax','tmin','rad_dif','precip','fsmc','swc']
cities=sorted(df['county'].unique())
# build full design matrix matching FEAT
def design(d):
    cols=[d[c].values.astype(float) for c in CONT]
    for c in cities: cols.append((d['county']==c).astype(float).values)
    return np.column_stack(cols)
X=design(df); Ytrue=df[['stem','leaf','grain']].values.astype(float)
# variable groups at ORIGINAL level
groups={}
for c in CONT: groups[c]=[FEAT.index(c)]
groups['site']=[FEAT.index(f'c_{c}') for c in cities]
VARS=CONT+['site']
pretty={'day':'DAP','gdd_cum':'thermal time','tmean':'Tmean','tmax':'Tmax','tmin':'Tmin',
        'rad_dif':'radiation','precip':'precip','fsmc':'soil moist. factor','swc':'soil water','site':'site'}

base=fwd(X)
def mse(a,b_): return np.mean((a-b_)**2,axis=0)
base_mse=mse(base,Ytrue)

# ---- permutation importance (original-variable level), per output ----
nrep=10
imp=np.zeros((len(VARS),3))
for vi,v in enumerate(VARS):
    idxs=groups[v]
    acc=np.zeros(3)
    for _ in range(nrep):
        Xp=X.copy(); perm=np.random.permutation(len(X))
        Xp[:,idxs]=X[perm][:,idxs]   # permute whole group together (keeps one-hot valid for site)
        acc+=(mse(fwd(Xp),Ytrue)-base_mse)
    imp[vi]=acc/nrep
imp=np.clip(imp,0,None)

# ---- pairwise interaction (Friedman H^2) via partial dependence, per output ----
S=X[np.random.choice(len(X),300,replace=False)]
def grid_vals(v):
    if v=='site': return None
    col=FEAT.index(v); vals=np.quantile(X[:,col],np.linspace(0.05,0.95,8))
    return np.unique(vals)
def pd1(v):
    # returns dict-less: array over grid, each (3,) mean prediction
    if v=='site':
        res=[]
        for c in cities:
            Sm=S.copy()
            for cc in cities: Sm[:,FEAT.index(f'c_{cc}')]=1.0 if cc==c else 0.0
            res.append(fwd(Sm).mean(0))
        return np.array(res)  # (ncity,3)
    g=grid_vals(v); col=FEAT.index(v); res=[]
    for val in g:
        Sm=S.copy(); Sm[:,col]=val; res.append(fwd(Sm).mean(0))
    return np.array(res)  # (ngrid,3)
def set_site(M,c):
    for cc in cities: M[:,FEAT.index(f'c_{cc}')]=1.0 if cc==c else 0.0
def pd2(v1,v2):
    g1=cities if v1=='site' else grid_vals(v1)
    g2=cities if v2=='site' else grid_vals(v2)
    out=np.zeros((len(g1),len(g2),3))
    for i,a in enumerate(g1):
        for j,cc in enumerate(g2):
            Sm=S.copy()
            if v1=='site': set_site(Sm,a)
            else: Sm[:,FEAT.index(v1)]=a
            if v2=='site': set_site(Sm,cc)
            else: Sm[:,FEAT.index(v2)]=cc
            out[i,j]=fwd(Sm).mean(0)
    return out,g1,g2
pd1c={v:pd1(v)-pd1(v).mean(0) for v in VARS}  # centered
H=np.zeros((len(VARS),len(VARS),3))
for i in range(len(VARS)):
    for j in range(i+1,len(VARS)):
        v1,v2=VARS[i],VARS[j]
        f12,g1,g2=pd2(v1,v2)
        f12c=f12-f12.mean(axis=(0,1),keepdims=True)
        f1=pd1c[v1]; f2=pd1c[v2]
        num=np.zeros(3); den=np.zeros(3)
        for a in range(len(g1)):
            for bb in range(len(g2)):
                diff=f12c[a,bb]-f1[a]-f2[bb]
                num+=diff**2; den+=f12c[a,bb]**2
        h2=np.where(den>0,num/den,0)
        H[i,j]=np.sqrt(np.clip(h2,0,1)); H[j,i]=H[i,j]
# scale interactions by geometric mean of the two importances so edges reflect magnitude
impn=imp/imp.max(0,keepdims=True)
Vint=H.copy()
# assemble per-output matrices: diag=importance, offdiag=interaction
labels=[pretty[v] for v in VARS]
mats={}
for k,r in enumerate(RESP):
    M=np.zeros((len(VARS),len(VARS)))
    for i in range(len(VARS)):
        M[i,i]=imp[i,k]
        for j in range(len(VARS)):
            if i!=j: M[i,j]=H[i,j,k]
    mats[r]=M
    pd.DataFrame(M,index=labels,columns=labels).to_csv(f'vivi_{r}.csv')
json.dump({'labels':labels,'resp':RESP,
           'imp':imp.tolist(),'H':H.tolist(),
           'imp_max':float(imp.max()),'int_max':float(H.max())},
          open('vivid_out.json','w'),indent=2)
print("labels:",labels)
for k,r in enumerate(RESP):
    order=np.argsort(-imp[:,k])
    print(f"\n{r} importance order:",[labels[o] for o in order[:6]])
    print(f"  top importances:",[round(imp[o,k],3) for o in order[:6]])
# top interactions
for k,r in enumerate(RESP):
    pairs=[]
    for i in range(len(VARS)):
        for j in range(i+1,len(VARS)):
            pairs.append((H[i,j,k],labels[i],labels[j]))
    pairs.sort(reverse=True)
    print(f"\n{r} top interactions:",[(round(p[0],3),p[1],p[2]) for p in pairs[:4]])
print("\nSAVED vivid_out.json + vivi_*.csv")
