import sys, numpy as np, pandas as pd
path = sys.argv[1]
df = pd.read_excel(path, sheet_name='Sheet1')
df = df.sort_values(['county','year','day']).reset_index(drop=True)

# cycle id
df['cycle'] = df['county'].astype(str) + '|' + df['year'].astype(str)

# developmental axis: accumulated thermal time (GDD base 8C) within each cycle
df['gdd'] = (df['tmean'] - 8.0).clip(lower=0)
df['gdd_cum'] = df.groupby('cycle')['gdd'].cumsum()

# responses (real t/ha): leaf=LDM, stem=SDM, grain=GDM
resp = {'stem':'SDM','leaf':'LDM','grain':'GDM'}

# predictors
cont = ['day','gdd_cum','tmean','tmax','tmin','rad_dif','precip','fsmc','swc']
cat  = ['county']   # single cultivar, rainfed only -> county is the only categorical

out = df[['cycle','county','year','day'] + cont + list(resp.keys())].copy()
out.to_csv('model_data_big.csv', index=False)
print("rows", len(out), "cycles", out['cycle'].nunique(), "cities", out['county'].nunique(), "years", out['year'].nunique())
print("cont predictors:", cont)
print("responses:", resp)
for c in resp: 
    print(f"  {c}: min={out[c].min():.3f} max={out[c].max():.3f} mean={out[c].mean():.3f}")
print("gdd_cum max:", out['gdd_cum'].max())
print("NaNs:", out.isna().sum().sum())
