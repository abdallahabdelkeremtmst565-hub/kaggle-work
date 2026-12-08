import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

D='/home/sandbox/.cache/kagglehub/competitions/house-prices-advanced-regression-techniques'
tr=pd.read_csv(f'{D}/train.csv'); te=pd.read_csv(f'{D}/test.csv')
y=np.log1p(tr['SalePrice'].values)
df=pd.concat([tr.drop(columns=['SalePrice']),te],axis=0,ignore_index=True)
qual={'None':0,'Po':1,'Fa':2,'TA':3,'Gd':4,'Ex':5}
for c in ['ExterQual','ExterCond','BsmtQual','BsmtCond','HeatingQC','KitchenQual','FireplaceQu',
          'GarageQual','GarageCond','PoolQC']:
    df[c]=df[c].map(qual).fillna(0)
for c in ['GarageYrBlt','MasVnrArea','TotalBsmtSF','BsmtFullBath','BsmtHalfBath']:
    df[c]=df[c].fillna(0)
df['TotalSF']=df['TotalBsmtSF']+df['1stFlrSF']+df['2ndFlrSF']
df['TotalBath']=df['FullBath']+0.5*df['HalfBath']+df['BsmtFullBath']+0.5*df['BsmtHalfBath']
df['Age']=df['YrSold']-df['YearBuilt']; df['RemodAge']=df['YrSold']-df['YearRemodAdd']
df['PorchSF']=df[['OpenPorchSF','EnclosedPorch','3SsnPorch','ScreenPorch']].sum(axis=1)
df['OverallGrade']=df['OverallQual']*df['OverallCond']; df['QualSF']=df['OverallQual']*df['GrLivArea']
df['LivLotRatio']=df['GrLivArea']/df['LotArea']
cat=[c for c in df.columns if df[c].dtype==object]
codes=df.copy()
for c in cat: codes[c]=codes[c].astype('category').cat.codes
Xc=codes.iloc[:len(tr)].values.astype(np.float32); Xtc=codes.iloc[len(tr):].values.astype(np.float32)
onehot=pd.get_dummies(df, columns=cat)
onehot=onehot.fillna(0)
Xo=onehot.iloc[:len(tr)].values.astype(np.float64); Xto=onehot.iloc[len(tr):].values.astype(np.float64)
print('shapes', Xc.shape, Xo.shape)

kf=list(KFold(5,shuffle=True,random_state=42).split(Xc))
def run_lgb():
    params=dict(objective='regression',metric='rmse',learning_rate=0.03,num_leaves=15,
                min_child_samples=10,feature_fraction=0.7,bagging_fraction=0.8,bagging_freq=1,
                lambda_l2=1.0,seed=42,n_jobs=4,verbosity=-1)
    oof=np.zeros(len(Xc)); p=np.zeros(len(Xtc))
    for i_tr,i_va in kf:
        m=lgb.train(params,lgb.Dataset(Xc[i_tr],y[i_tr]),num_boost_round=4000,
                    valid_sets=[lgb.Dataset(Xc[i_va],y[i_va])],callbacks=[lgb.early_stopping(150,verbose=False)])
        oof[i_va]=m.predict(Xc[i_va],num_iteration=m.best_iteration)
        p+=m.predict(Xtc,num_iteration=m.best_iteration)/5
    return oof,p
def run_ridge(alpha):
    oof=np.zeros(len(Xc)); p=np.zeros(len(Xtc))
    for i_tr,i_va in kf:
        m=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(Xo[i_tr],y[i_tr])
        oof[i_va]=m.predict(Xo[i_va]); p+=m.predict(Xto)/5
    return oof,p
def run_et():
    oof=np.zeros(len(Xc)); p=np.zeros(len(Xtc))
    for i_tr,i_va in kf:
        m=ExtraTreesRegressor(n_estimators=500,min_samples_leaf=1,max_features=0.6,random_state=42,n_jobs=4).fit(Xc[i_tr],y[i_tr])
        oof[i_va]=m.predict(Xc[i_va]); p+=m.predict(Xtc)/5
    return oof,p

models={}
models['lgb']=run_lgb()
best_ridge=None
for a in (1,3,10,30):
    o,p=run_ridge(a); r=mean_squared_error(y,o)**0.5
    print('ridge alpha',a,'rmse',round(r,4),flush=True)
    if best_ridge is None or r<best_ridge[0]: best_ridge=(r,a,o,p)
models['ridge']=(best_ridge[2],best_ridge[3])
models['et']=run_et()
for k,(o,p) in models.items():
    print(k,'OOF RMSE',round(mean_squared_error(y,o)**0.5,4),flush=True)
O=np.column_stack([v[0] for v in models.values()])
P=np.column_stack([v[1] for v in models.values()])
from itertools import product
best=(9,None)
for w in product(np.arange(0,1.05,0.1),repeat=len(models)):
    if abs(sum(w)-1)>1e-9: continue
    r=mean_squared_error(y,O@np.array(w))**0.5
    if r<best[0]: best=(r,w)
print('best blend',round(best[0],4),dict(zip(models.keys(),[round(x,2) for x in best[1]])),flush=True)
pred=P@np.array(best[1])
pd.DataFrame({'Id':te['Id'],'SalePrice':np.expm1(pred).clip(0)}).to_csv('/tmp/hp/ensemble_sub.csv',index=False)
print('wrote ensemble submission')
