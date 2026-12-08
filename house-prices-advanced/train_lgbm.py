import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

D = '/home/sandbox/.cache/kagglehub/competitions/house-prices-advanced-regression-techniques'
tr = pd.read_csv(f'{D}/train.csv'); te = pd.read_csv(f'{D}/test.csv')
y = np.log1p(tr['SalePrice'].values)
df = pd.concat([tr.drop(columns=['SalePrice']), te], axis=0, ignore_index=True)

qual = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
for c in ['ExterQual','ExterCond','BsmtQual','BsmtCond','HeatingQC','KitchenQual',
          'FireplaceQu','GarageQual','GarageCond','PoolQC']:
    if c in df:
        df[c] = df[c].map(qual).fillna(0)
for c in ['GarageYrBlt','MasVnrArea','TotalBsmtSF','BsmtFullBath','BsmtHalfBath']:
    df[c] = df[c].fillna(0)

df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
df['TotalBath'] = df['FullBath'] + 0.5*df['HalfBath'] + df['BsmtFullBath'] + 0.5*df['BsmtHalfBath']
df['Age'] = df['YrSold'] - df['YearBuilt']
df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']
df['HasPool'] = (df['PoolArea'] > 0).astype(int)
df['Has2nd'] = (df['2ndFlrSF'] > 0).astype(int)
df['PorchSF'] = df[['OpenPorchSF','EnclosedPorch','3SsnPorch','ScreenPorch']].sum(axis=1)
df['OverallGrade'] = df['OverallQual'] * df['OverallCond']
df['QualSF'] = df['OverallQual'] * df['GrLivArea']
df['LivLotRatio'] = df['GrLivArea'] / df['LotArea']

cat = [c for c in df.columns if df[c].dtype == object]
for c in cat:
    df[c] = df[c].astype('category').cat.codes

X = df.iloc[:len(tr)].values.astype(np.float32)
Xt = df.iloc[len(tr):].values.astype(np.float32)
print('features', X.shape, 'categorical cols', len(cat))

params = dict(objective='regression', metric='rmse', learning_rate=0.03, num_leaves=15,
              min_child_samples=10, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, seed=42, n_jobs=4, verbosity=-1)
oof = np.zeros(len(X)); pred = np.zeros(len(Xt))
for f, (i_tr, i_va) in enumerate(KFold(5, shuffle=True, random_state=42).split(X), 1):
    m = lgb.train(params, lgb.Dataset(X[i_tr], y[i_tr]), num_boost_round=4000,
                  valid_sets=[lgb.Dataset(X[i_va], y[i_va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    oof[i_va] = m.predict(X[i_va], num_iteration=m.best_iteration)
    pred += m.predict(Xt, num_iteration=m.best_iteration) / 5
    print(f'fold {f}: rmse log {mean_squared_error(y[i_va], oof[i_va])**0.5:.4f} iters {m.best_iteration}')

print('OOF RMSE (log):', round(mean_squared_error(y, oof)**0.5, 4))
print('OOF RMSE (dollars):', round(mean_squared_error(np.expm1(y), np.expm1(oof))**0.5, 1))
sub = pd.DataFrame({'Id': te['Id'], 'SalePrice': np.expm1(pred).clip(0)})
sub.to_csv('/tmp/hp/submission.csv', index=False)
print('wrote submission', sub.shape, 'mean price', round(sub['SalePrice'].mean(), 0))
