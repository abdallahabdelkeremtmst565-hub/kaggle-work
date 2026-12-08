import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from scipy.sparse import hstack

D='/tmp/dl/nlp-getting-started'
tr=pd.read_csv(f'{D}/train.csv'); te=pd.read_csv(f'{D}/test.csv')
def prep(d):
    txt=(d['text'].fillna('')+' '+(d['keyword'].fillna('')+' ')*2+(d['location'].fillna('')).fillna(''))
    return txt.values
trt, tet = prep(tr), prep(te)
allt=np.concatenate([trt,tet])
w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=200000)
c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=200000)
A=hstack([w.fit_transform(allt), c.fit_transform(allt)]).tocsr()
X,Xt=A[:len(tr)],A[len(tr):]
y=tr['target'].values
print('features',A.shape,flush=True)
oof=np.zeros(len(y)); 
for i_tr,i_va in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
    m=LogisticRegression(C=1.0,max_iter=2000,n_jobs=4).fit(X[i_tr],y[i_tr])
    oof[i_va]=m.predict_proba(X[i_va])[:,1]
best=(0.5,0)
for th in np.arange(0.35,0.66,0.02):
    f=f1_score(y,(oof>th).astype(int))
    if f>best[1]: best=(th,f)
print('best threshold',round(best[0],2),'OOF F1',round(best[1],4),flush=True)
m=LogisticRegression(C=1.0,max_iter=2000,n_jobs=4).fit(X,y)
p=m.predict_proba(Xt)[:,1]
pd.DataFrame({'id':te['id'],'target':(p>best[0]).astype(int)}).to_csv('/tmp/nlp_v2.csv',index=False)
print('wrote',len(p),'positive share',round((p>best[0]).mean(),3))
