import pandas as pd, numpy as np, lightgbm as lgb, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

t0=time.time()
tr = pd.read_csv('/tmp/pg-s6e12/train.csv'); te = pd.read_csv('/tmp/pg-s6e12/test.csv')
y = (tr['attrition']=='Yes').astype(int).values
tr = tr.drop(columns=['attrition']); ids = te['id'].values
full = pd.concat([tr.drop(columns=['id']), te.drop(columns=['id'])], axis=0)
for c in full.columns:
    if full[c].dtype==object or full[c].dtype==bool:
        full[c]=full[c].astype('category').cat.codes.astype('int16')
X=full.iloc[:len(tr)].reset_index(drop=True); Xt=full.iloc[len(tr):].reset_index(drop=True)
Xa,Xb,ya,yb = train_test_split(X,y,test_size=0.15,random_state=42,stratify=y)
p=dict(objective='binary',metric='auc',learning_rate=0.06,num_leaves=63,min_child_samples=80,
       feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,n_jobs=4,verbosity=-1,seed=42)
m=lgb.train(p, lgb.Dataset(Xa,ya), num_boost_round=1500, valid_sets=[lgb.Dataset(Xb,yb)],
            callbacks=[lgb.early_stopping(80,verbose=False)])
auc=roc_auc_score(yb, m.predict(Xb,num_iteration=m.best_iteration))
print(f'holdout AUC {auc:.5f} iters {m.best_iteration} t={time.time()-t0:.0f}s', flush=True)
# refit on all data with slightly more rounds
m2=lgb.train(p, lgb.Dataset(X,y), num_boost_round=int(m.best_iteration*1.05))
pred=m2.predict(Xt)
sub=pd.DataFrame({'id':ids,'attrition':pred}); sub.to_csv('/tmp/submission_s6e12.csv',index=False)
print('rows',len(sub),'mean',round(float(pred.mean()),4),'t',round(time.time()-t0))
imp=pd.Series(m2.feature_importance('gain'),index=X.columns).sort_values(ascending=False).head(8)
print({k:int(v) for k,v in imp.items()})
