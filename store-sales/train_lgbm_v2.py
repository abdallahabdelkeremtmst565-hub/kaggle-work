import numpy as np, pandas as pd, lightgbm as lgb, time
t0=time.time()
D='/tmp/dl/store-sales-time-series-forecasting'
tr=pd.read_csv(f'{D}/train.csv', usecols=['store_nbr','family'])
te=pd.read_csv(f'{D}/test.csv', parse_dates=['date'])
Xtr=np.load('Xtr.npy'); ytr=np.load('ytr.npy'); Xva=np.load('Xva.npy'); yva=np.load('yva.npy'); Xte=np.load('Xte.npy')
# pair cap from training history
cap=np.expm1(ytr.reshape(-1, len(Xtr)//1 if False else 1782).max(axis=0)) if False else None
params=dict(objective='regression', metric='rmse', learning_rate=0.08, num_leaves=127,
            min_child_samples=50, feature_fraction=0.85, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=1.0, seed=42, n_jobs=4, verbosity=-1)
dtr=lgb.Dataset(Xtr,ytr); dva=lgb.Dataset(Xva,yva,reference=dtr)
m=lgb.train(params,dtr,num_boost_round=900,valid_sets=[dva],
            callbacks=[lgb.early_stopping(50,verbose=False)])
def rmsle(a,b): return float(np.sqrt(np.mean((np.log1p(a)-np.log1p(b))**2)))
truth=np.expm1(yva)
for tag, raw in (('val', m.predict(Xva,num_iteration=m.best_iteration)),):
    p=np.clip(np.expm1(raw),0,None)
    print(tag,'raw',round(rmsle(truth,p),5),'max pred',round(p.max(),1),flush=True)
    for capv in (None,2000,5000,10000):
        q=p.copy()
        if capv: q=np.minimum(q,capv)
        for fl in (0.0,0.3,0.5):
            qq=np.where(q<fl,0.0,q)
            print(' cap',capv,'floor',fl,'->',round(rmsle(truth,qq),5),flush=True)
print('best iter',m.best_iteration,flush=True)
pt=np.clip(np.expm1(m.predict(Xte,num_iteration=m.best_iteration)),0,None)
store_ids=sorted(tr['store_nbr'].unique()); families=sorted(tr['family'].unique())
dates=sorted(te['date'].unique())
idx=pd.MultiIndex.from_product([dates,store_ids,families],names=['date','store_nbr','family'])
pred=pd.DataFrame({'date':idx.get_level_values('date'),'store_nbr':idx.get_level_values('store_nbr'),
                   'family':idx.get_level_values('family'),'sales':pt})
sub=te.merge(pred,on=['date','store_nbr','family'],how='left')[['id','sales']]
print('test max',round(pt.max(),1),'mean',round(sub['sales'].mean(),1),flush=True)
sub.to_csv('submission5_raw.csv',index=False)
print('done',round(time.time()-t0,1),'s')
