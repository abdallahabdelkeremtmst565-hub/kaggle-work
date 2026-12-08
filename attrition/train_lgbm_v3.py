import pandas as pd, numpy as np, lightgbm as lgb, time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
t0=time.time()
tr=pd.read_csv('/tmp/pg-s6e12/train.csv'); te=pd.read_csv('/tmp/pg-s6e12/test.csv')
y=(tr['attrition']=='Yes').astype(int).values
ids=te['id'].values
tr=tr.drop(columns=['attrition'])
full=pd.concat([tr.drop(columns=['id']),te.drop(columns=['id'])],axis=0,ignore_index=True)
cat=[c for c in full.columns if full[c].dtype==object or full[c].dtype==bool]
for c in cat: full[c]=full[c].astype('category').cat.codes.astype('int16')
# engineered
full['income_per_level']=full['monthly_income']/(full['job_level']+1)
full['income_per_year_worked']=full['monthly_income']/(full['total_working_years']+1)
full['stagnation']=full['years_at_company']-full['years_since_promotion']
full['promo_rate']=full['years_since_promotion']/(full['years_at_company']+1)
full['hike_x_years']=full['salary_hike_pct']*full['years_at_company']
full['burnout_x_engagement']=full['burnout_score']*full['engagement_score']
full['support_plus_balance']=full['manager_support_score']+full['work_life_balance_score']
full['stress']=full['burnout_score']-full['work_life_balance_score']
full['hours_per_week']=full['overtime_hours_per_week']+40
full['overtime_share']=full['overtime_hours_per_week']/(full['overtime_hours_per_week']+40)
full['travel_per_year']=full['business_travel_days_per_year']
full['companies_per_year']=full['num_prior_companies']/(full['total_working_years']+1)
full['commute_per_income']=full['commute_minutes']/(full['monthly_income']+1)
full['training_per_year']=full['training_hours']/(full['years_at_company']+1)
print('features',full.shape,round(time.time()-t0,1),'s',flush=True)
X=full.iloc[:len(tr)].reset_index(drop=True); Xt=full.iloc[len(tr):].reset_index(drop=True)
params=dict(objective='binary',metric='auc',learning_rate=0.10,num_leaves=63,min_child_samples=200,
            feature_fraction=0.75,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,
            n_jobs=4,verbosity=-1,seed=42)
oof=np.zeros(len(X)); pred=np.zeros(len(Xt))
for k,(i_tr,i_va) in enumerate(StratifiedKFold(4,shuffle=True,random_state=42).split(X,y),1):
    m=lgb.train(params,lgb.Dataset(X.iloc[i_tr],y[i_tr]),num_boost_round=350,
                valid_sets=[lgb.Dataset(X.iloc[i_va],y[i_va])],
                callbacks=[lgb.early_stopping(40,verbose=False)])
    oof[i_va]=m.predict(X.iloc[i_va],num_iteration=m.best_iteration)
    pred+=m.predict(Xt,num_iteration=m.best_iteration)/4
    print(f'fold {k} auc {roc_auc_score(y[i_va],oof[i_va]):.5f} iters {m.best_iteration}',round(time.time()-t0,1),'s',flush=True)
print('OOF AUC',round(roc_auc_score(y,oof),5))
pd.DataFrame({'id':ids,'attrition':pred}).to_csv('/tmp/attrition_v3.csv',index=False)
print('wrote',round(time.time()-t0,1),'s')
