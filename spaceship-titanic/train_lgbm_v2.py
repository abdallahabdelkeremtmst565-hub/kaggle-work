import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
D='/tmp/dl/spaceship-titanic'
tr=pd.read_csv(f'{D}/train.csv'); te=pd.read_csv(f'{D}/test.csv')
y=(tr['Transported']==True).astype(int).values
df=pd.concat([tr.drop(columns=['Transported']),te],ignore_index=True)
spend=['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']
df['spend']=df[spend].sum(axis=1)
df['no_spend']=(df['spend'].fillna(0)==0).astype(int)
parts=df['Cabin'].str.split('/',expand=True)
df['deck']=parts[0]; df['side']=parts[2]
df['cabin_num']=pd.to_numeric(parts[1],errors='coerce')
df['group']=df['PassengerId'].str.split('_').str[0].astype(int)
df['group_size']=df.groupby('group')['PassengerId'].transform('count')
df['grp_spend_mean']=df.groupby('group')['spend'].transform('mean')
df['grp_no_spend']=df.groupby('group')['no_spend'].transform('mean')
df['grp_age_mean']=df.groupby('group')['Age'].transform('mean')
df['grp_cryo']=df.groupby('group')['CryoSleep'].transform(lambda s: s.astype(float).mean())
df['cabin_share']=df.groupby('Cabin')['PassengerId'].transform('count')
df['cryo']=df['CryoSleep'].map({True:1,False:0})
df['vip']=df['VIP'].map({True:1,False:0})
for c in ['HomePlanet','Destination','deck','side']:
    df[c]=df[c].astype('category').cat.codes
cols=['HomePlanet','cryo','Destination','Age','vip']+spend+['spend','no_spend','deck','side',
      'cabin_num','group_size','grp_spend_mean','grp_no_spend','grp_age_mean','grp_cryo','cabin_share']
X=df.iloc[:len(tr)][cols].values.astype(np.float32); Xt=df.iloc[len(tr):][cols].values.astype(np.float32)
params=dict(objective='binary',metric='auc',learning_rate=0.03,num_leaves=31,min_child_samples=20,
            feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,seed=42,n_jobs=4,verbosity=-1)
oof=np.zeros(len(X)); pred=np.zeros(len(Xt))
for i_tr,i_va in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
    m=lgb.train(params,lgb.Dataset(X[i_tr],y[i_tr]),num_boost_round=1200,
                valid_sets=[lgb.Dataset(X[i_va],y[i_va])],callbacks=[lgb.early_stopping(80,verbose=False)])
    oof[i_va]=m.predict(X[i_va],num_iteration=m.best_iteration)
    pred+=m.predict(Xt,num_iteration=m.best_iteration)/5
print('OOF accuracy',round(accuracy_score(y,oof>0.5),5))
pd.DataFrame({'PassengerId':te['PassengerId'],'Transported':pred>0.5}).to_csv('/tmp/spaceship_v4.csv',index=False)
print('wrote',len(pred))
