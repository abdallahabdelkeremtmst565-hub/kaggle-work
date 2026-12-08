import numpy as np, pandas as pd, lightgbm as lgb, time
from sklearn.metrics import mean_squared_error
t0=time.time()
D='/tmp/dl/store-sales-time-series-forecasting'
tr=pd.read_csv(f'{D}/train.csv', usecols=['store_nbr','family'])
te=pd.read_csv(f'{D}/test.csv', parse_dates=['date'])
Xtr=np.load('/tmp/store/Xtr.npy'); ytr=np.load('/tmp/store/ytr.npy')
Xva=np.load('/tmp/store/Xva.npy'); yva=np.load('/tmp/store/yva.npy')
Xte=np.load('/tmp/store/Xte.npy')
params=dict(objective='regression', metric='rmse', learning_rate=0.08, num_leaves=127,
            min_child_samples=50, feature_fraction=0.85, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=1.0, seed=42, n_jobs=4, verbosity=-1)
dtr=lgb.Dataset(Xtr,ytr); dva=lgb.Dataset(Xva,yva,reference=dtr)
m=lgb.train(params,dtr,num_boost_round=600,valid_sets=[dva],
            callbacks=[lgb.early_stopping(40,verbose=False)])
pv=m.predict(Xva,num_iteration=m.best_iteration)
print('best iter',m.best_iteration,'val RMSLE',round(mean_squared_error(yva,pv)**0.5,5),flush=True)
pt=m.predict(Xte,num_iteration=m.best_iteration)

store_ids=sorted(tr['store_nbr'].unique()); families=sorted(tr['family'].unique())
dates=sorted(te['date'].unique())
idx=pd.MultiIndex.from_product([dates,store_ids,families],names=['date','store_nbr','family'])
pred=pd.DataFrame({'date':idx.get_level_values('date'),'store_nbr':idx.get_level_values('store_nbr'),
                   'family':idx.get_level_values('family'),'sales':np.expm1(pt).clip(0)})
print('pred rows',len(pred),'test rows',len(te),flush=True)
sub=te.merge(pred,on=['date','store_nbr','family'],how='left')[['id','sales']]
print('merged',len(sub),'missing',int(sub['sales'].isna().sum()),'mean',round(sub['sales'].mean(),1),flush=True)
sub.to_csv('/tmp/store/submission2.csv',index=False)
print('done',round(time.time()-t0,1),'s')
