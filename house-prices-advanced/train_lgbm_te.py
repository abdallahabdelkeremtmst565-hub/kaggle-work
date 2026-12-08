import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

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
df['BsmtFin']=df['BsmtFinSF1']+df['BsmtFinSF2']
df['GarageScore']=df['GarageArea']*df['GarageCars']
cat=[c for c in df.columns if df[c].dtype==object]
TE_COLS=['Neighborhood','Exterior1st','Exterior2nd','SaleType','Condition1']
codes=df.copy()
for c in cat: codes[c]=codes[c].astype('category').cat.codes
n=len(tr)
kf=list(KFold(5,shuffle=True,random_state=42).split(np.arange(n)))
for c in TE_COLS:
    col=codes[c].values
    enc=np.zeros(n)
    for i_tr,i_va in kf:
        m=pd.Series(y[i_tr]).groupby(pd.Series(col[:n][i_tr])).mean()
        enc[i_va]=pd.Series(col[i_va]).map(m).fillna(y[i_tr].mean()).values
    full=pd.Series(y).groupby(pd.Series(col[:n])).mean()
    codes.loc[:n-1, c+'_te']=enc
    codes.loc[n:, c+'_te']=pd.Series(col[n:]).map(full).fillna(y.mean()).values
cols=[c for c in codes.columns if c!='Id']
X=codes.iloc[:n][cols].values.astype(np.float32); Xt=codes.iloc[n:][cols].values.astype(np.float32)
params=dict(objective='regression',metric='rmse',learning_rate=0.03,num_leaves=15,min_child_samples=10,
            feature_fraction=0.7,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,seed=42,n_jobs=4,verbosity=-1)
oof=np.zeros(n); pred=np.zeros(len(Xt))
for i_tr,i_va in kf:
    m=lgb.train(params,lgb.Dataset(X[i_tr],y[i_tr]),num_boost_round=4000,
                valid_sets=[lgb.Dataset(X[i_va],y[i_va])],callbacks=[lgb.early_stopping(150,verbose=False)])
    oof[i_va]=m.predict(X[i_va],num_iteration=m.best_iteration)
    pred+=m.predict(Xt,num_iteration=m.best_iteration)/5
print('OOF RMSE log',round(mean_squared_error(y,oof)**0.5,4),'dollars',round(mean_squared_error(np.expm1(y),np.expm1(oof))**0.5,1))
pd.DataFrame({'Id':te['Id'],'SalePrice':np.expm1(pred).clip(0)}).to_csv('/tmp/hp/te_sub.csv',index=False)
print('wrote')
