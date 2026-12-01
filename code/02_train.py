import os, json, numpy as np, pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

SEED=123; np.random.seed(SEED); tf.random.set_seed(SEED)
df = pd.read_csv('model_data_big.csv')
RESP=['stem','leaf','grain']; NAME={'stem':'SDM','leaf':'LDM','grain':'GDM'}
CONT=['gdd_cum','tmean','tmax','tmin','rad_dif','precip','fsmc','swc']
cities=sorted(df['county'].unique()); years=sorted(df['year'].unique())

def onehot(d, cats): 
    m=pd.DataFrame({f'c_{c}':(d['county']==c).astype(float).values for c in cats})
    return m
CATS=cities
Xc = np.hstack([df[CONT].values.astype(float), onehot(df,CATS).values])
Y  = df[RESP].values.astype(float)
FEAT = CONT + [f'c_{c}' for c in CATS]

def build(nin,nout):
    m=tf.keras.Sequential([tf.keras.layers.Input((nin,)),
        tf.keras.layers.Dense(256,activation='relu'),tf.keras.layers.Dropout(0.1),
        tf.keras.layers.Dense(128,activation='relu'),
        tf.keras.layers.Dense(64,activation='relu'),
        tf.keras.layers.Dense(nout)])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='mse'); return m

# ---- final model on ALL data ----
xs=StandardScaler().fit(Xc); ys=StandardScaler().fit(Y)
model=build(Xc.shape[1],Y.shape[1])
es=tf.keras.callbacks.EarlyStopping(patience=20,restore_best_weights=True,monitor='val_loss')
model.fit(xs.transform(Xc),ys.transform(Y),validation_split=0.15,epochs=300,batch_size=256,verbose=0,callbacks=[es])
pred_in=ys.inverse_transform(model.predict(xs.transform(Xc),verbose=0))
insample={NAME[r]:{'R2':round(float(r2_score(Y[:,i],pred_in[:,i])),3),
                   'RMSE':round(float(np.sqrt(mean_squared_error(Y[:,i],pred_in[:,i]))),3)} for i,r in enumerate(RESP)}
print("IN-SAMPLE:",insample,flush=True)
np.savez('pred_insample.npz', Y=Y, P=pred_in, resp=RESP)

# save scalers + weights for genuine-R vivi rerun
os.makedirs('weights',exist_ok=True)
for i,l in enumerate([ly for ly in model.layers if l.__class__.__name__=='Dense'] if False else [ly for ly in model.layers if isinstance(ly,tf.keras.layers.Dense)]):
    w,b=l.get_weights(); np.savetxt(f'weights/W{i+1}.csv',w,delimiter=','); np.savetxt(f'weights/b{i+1}.csv',b,delimiter=',')
json.dump({'feat':FEAT,'x_mean':xs.mean_.tolist(),'x_scale':xs.scale_.tolist(),
           'y_mean':ys.mean_.tolist(),'y_scale':ys.scale_.tolist(),'resp':[NAME[r] for r in RESP]},
          open('weights/meta.json','w'))

# ---- pooled leave-one-city-out predictions (climate only, honest out-of-sample) ----
Xcl=df[CONT].values.astype(float)
loco_pred=np.full_like(Y,np.nan)
for ci in cities:
    te=(df['county']==ci).values
    xs2=StandardScaler().fit(Xcl[~te]); ys2=StandardScaler().fit(Y[~te])
    m2=build(Xcl.shape[1],Y.shape[1])
    m2.fit(xs2.transform(Xcl[~te]),ys2.transform(Y[~te]),validation_split=0.15,epochs=150,batch_size=512,verbose=0,
           callbacks=[tf.keras.callbacks.EarlyStopping(patience=12,restore_best_weights=True)])
    loco_pred[te]=ys2.inverse_transform(m2.predict(xs2.transform(Xcl[te]),verbose=0))
    print("LOCO",ci,flush=True)
np.savez('pred_loco.npz',Y=Y,P=loco_pred,city=df['county'].values,year=df['year'].values,resp=RESP)
loco={NAME[r]:{'R2':round(float(r2_score(Y[:,i],loco_pred[:,i])),3),
               'RMSE':round(float(np.sqrt(mean_squared_error(Y[:,i],loco_pred[:,i]))),3)} for i,r in enumerate(RESP)}
print("LOCO POOLED:",loco,flush=True)
json.dump({'insample':insample,'loco':loco},open('final_metrics.json','w'),indent=2)
print("SAVED final_metrics.json")
