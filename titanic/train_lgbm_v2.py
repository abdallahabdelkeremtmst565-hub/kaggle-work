import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score

import kagglehub, os
D=kagglehub.competition_download('titanic')
tr=pd.read_csv(f'{D}/train.csv'); te=pd.read_csv(f'{D}/test.csv')
y=tr['Survived'].values
df=pd.concat([tr.drop(columns=['Survived']),te],ignore_index=True)

df['Title']=df['Name'].str.extract(r',\s*([^\.]+)\.')[0].str.strip()
title_map={'Mr':'Mr','Mrs':'Mrs','Miss':'Miss','Master':'Master','Ms':'Miss','Mlle':'Miss','Mme':'Mrs'}
df['Title']=df['Title'].map(lambda t: title_map.get(t,'Rare'))
df['FamilySize']=df['SibSp']+df['Parch']+1
df['IsAlone']=(df['FamilySize']==1).astype(int)
df['Deck']=df['Cabin'].str[0].fillna('U')
df['CabinCount']=df['Cabin'].str.split().str.len().fillna(0)
df['TicketPrefix']=df['Ticket'].str.replace(r'[\./]','',regex=True).str.extract(r'^([A-Za-z]+)')[0].fillna('NONE')
df['FarePerPerson']=df['Fare']/(df['FamilySize'])
df['Age']=df['Age'].fillna(df.groupby(['Title','Pclass'])['Age'].transform('median'))
df['Fare']=df['Fare'].fillna(df.groupby('Pclass')['Fare'].transform('median'))
df['Embarked']=df['Embarked'].fillna('S')

df['Sex']=(df['Sex']=='male').astype(int)
for c in ['Title','Deck','TicketPrefix','Embarked']:
    df[c]=df[c].astype('category').cat.codes
cols=['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked','Title','FamilySize','IsAlone',
      'Deck','CabinCount','FarePerPerson']
X=df.iloc[:len(tr)][cols].values.astype(np.float32)
Xt=df.iloc[len(tr):][cols].values.astype(np.float32)
print('features',X.shape)

params=dict(objective='binary',metric='auc',learning_rate=0.02,num_leaves=7,min_child_samples=20,
            feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,seed=42,
            n_jobs=4,verbosity=-1)
oof=np.zeros(len(X)); pred=np.zeros(len(Xt))
for i_tr,i_va in StratifiedKFold(10,shuffle=True,random_state=42).split(X,y):
    m=lgb.train(params,lgb.Dataset(X[i_tr],y[i_tr]),num_boost_round=1500,
                valid_sets=[lgb.Dataset(X[i_va],y[i_va])],
                callbacks=[lgb.early_stopping(100,verbose=False)])
    oof[i_va]=m.predict(X[i_va],num_iteration=m.best_iteration)
    pred+=m.predict(Xt,num_iteration=m.best_iteration)/10
print('OOF AUC',round(roc_auc_score(y,oof),4),'OOF acc',round(accuracy_score(y,oof>0.5),4))
pd.DataFrame({'PassengerId':te['PassengerId'],'Survived':(pred>0.5).astype(int)}).to_csv('/tmp/titanic/submission_v2.csv',index=False)
print('wrote submission')
