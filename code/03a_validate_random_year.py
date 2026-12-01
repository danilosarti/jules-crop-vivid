import os,json,numpy as np,pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_squared_error
np.random.seed(123);tf.random.set_seed(123)
df=pd.read_csv('model_data_big.csv');RESP=['stem','leaf','grain'];NAME=['SDM','LDM','GDM']
CONT=['gdd_cum','tmean','tmax','tmin','rad_dif','precip','fsmc','swc']
cities=sorted(df['county'].unique());years=sorted(df['year'].unique())
def oh(d): return pd.DataFrame({f'c_{c}':(d['county']==c).astype(float) for c in cities}).values
Y=df[RESP].values.astype(float)
Xc=np.hstack([df[CONT].values.astype(float),oh(df)])
def build(n):
    m=tf.keras.Sequential([tf.keras.layers.Input((n,)),tf.keras.layers.Dense(256,activation='relu'),
      tf.keras.layers.Dropout(0.1),tf.keras.layers.Dense(128,activation='relu'),
      tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dense(3)])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='mse');return m
def fp(Xtr,Ytr,Xte):
    xs=StandardScaler().fit(Xtr);ys=StandardScaler().fit(Ytr);m=build(Xtr.shape[1])
    m.fit(xs.transform(Xtr),ys.transform(Ytr),validation_split=.15,epochs=150,batch_size=512,verbose=0,
      callbacks=[tf.keras.callbacks.EarlyStopping(patience=12,restore_best_weights=True)])
    return ys.inverse_transform(m.predict(xs.transform(Xte),verbose=0))
def mt(yt,yp): return {NAME[i]:{'R2':round(float(r2_score(yt[:,i],yp[:,i])),3),'RMSE':round(float(np.sqrt(mean_squared_error(yt[:,i],yp[:,i]))),3)} for i in range(3)}
res={}
idx=np.arange(len(df));np.random.shuffle(idx);cut=int(.75*len(idx));tr,te=idx[:cut],idx[cut:]
res['random_test']=mt(Y[te],fp(Xc[tr],Y[tr],Xc[te]));print("random",res['random_test'],flush=True)
# leave-one-year-out (with county)
yt=[];yp=[]
for yr in years:
    m=(df['year']==yr).values;yp.append(fp(Xc[~m],Y[~m],Xc[m]));yt.append(Y[m]);print("LOYO",yr,flush=True)
res['leave_one_year_out']=mt(np.vstack(yt),np.vstack(yp));print("LOYO",res['leave_one_year_out'],flush=True)
json.dump(res,open('validate2.json','w'),indent=2);print("SAVED")
