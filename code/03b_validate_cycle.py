import os,json,numpy as np,pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.model_selection import GroupKFold
np.random.seed(123);tf.random.set_seed(123)
df=pd.read_csv('model_data_big.csv');RESP=['stem','leaf','grain'];NAME=['SDM','LDM','GDM']
CONT=['gdd_cum','tmean','tmax','tmin','rad_dif','precip','fsmc','swc']
cities=sorted(df['county'].unique())
df['cycle']=df['county'].astype(str)+'|'+df['year'].astype(str)
def oh(d): return pd.DataFrame({f'c_{c}':(d['county']==c).astype(float) for c in cities}).values
Y=df[RESP].values.astype(float)
Xc=np.hstack([df[CONT].values.astype(float),oh(df)])
def build(n):
    m=tf.keras.Sequential([tf.keras.layers.Input((n,)),tf.keras.layers.Dense(256,activation='relu'),
      tf.keras.layers.Dropout(0.1),tf.keras.layers.Dense(128,activation='relu'),
      tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dense(3)])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='mse');return m
# leave-one-cycle-out via grouped K-fold (whole cycles excluded; sites/years still represented)
groups=df['cycle'].values
gkf=GroupKFold(n_splits=14)
P=np.full_like(Y,np.nan)
for k,(tr,te) in enumerate(gkf.split(Xc,Y,groups)):
    xs=StandardScaler().fit(Xc[tr]);ys=StandardScaler().fit(Y[tr])
    m=build(Xc.shape[1]);m.fit(xs.transform(Xc[tr]),ys.transform(Y[tr]),validation_split=.15,epochs=150,
      batch_size=512,verbose=0,callbacks=[tf.keras.callbacks.EarlyStopping(patience=12,restore_best_weights=True)])
    P[te]=ys.inverse_transform(m.predict(xs.transform(Xc[te]),verbose=0))
    print("cycle-fold",k,"n_test_cycles",len(np.unique(groups[te])),flush=True)
res={NAME[i]:{'R2':round(float(r2_score(Y[:,i],P[:,i])),3),'RMSE':round(float(np.sqrt(mean_squared_error(Y[:,i],P[:,i]))),3)} for i in range(3)}
json.dump(res,open('cycle_cv.json','w'),indent=2)
print("LEAVE-ONE-CYCLE-OUT (grouped):",res)
