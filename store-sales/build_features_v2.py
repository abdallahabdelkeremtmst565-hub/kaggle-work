import numpy as np, pandas as pd, time
t0=time.time()
D='/tmp/dl/store-sales-time-series-forecasting'
tr=pd.read_csv(f'{D}/train.csv', parse_dates=['date'])
te=pd.read_csv(f'{D}/test.csv', parse_dates=['date'])
oil=pd.read_csv(f'{D}/oil.csv', parse_dates=['date'])
stores=pd.read_csv(f'{D}/stores.csv')
print('loaded', tr.shape, te.shape, round(time.time()-t0,1),'s', flush=True)

families=sorted(tr['family'].unique()); store_ids=sorted(tr['store_nbr'].unique())
cols=pd.MultiIndex.from_product([store_ids, families])
M=tr.pivot_table(index='date', columns=['store_nbr','family'], values='sales', aggfunc='sum').reindex(columns=cols)
all_dates=pd.date_range(M.index.min(), te['date'].max(), freq='D')
M=M.reindex(all_dates)
S=np.log1p(M.values).astype(np.float32)
print('pivot', S.shape, round(time.time()-t0,1),'s', flush=True)

Pt=te.pivot_table(index='date', columns=['store_nbr','family'], values='onpromotion', aggfunc='sum').reindex(columns=cols)
Pm=tr.pivot_table(index='date', columns=['store_nbr','family'], values='onpromotion', aggfunc='sum').reindex(columns=cols).reindex(all_dates)
Pm.loc[Pt.index]=Pt.values
PR=np.nan_to_num(Pm.values, nan=0.0).astype(np.float32)

V=(~np.isnan(S)).astype(np.float32)
S0=np.nan_to_num(S, nan=0.0)
z=np.zeros((1,S.shape[1]), dtype=np.float32)
Ps=np.vstack([z, np.cumsum(S0,axis=0)])
Pc=np.vstack([z, np.cumsum(V,axis=0)])
Ps2=np.vstack([z, np.cumsum(S0*S0,axis=0)])
print('prefix sums', round(time.time()-t0,1),'s', flush=True)

def win_mean(t, L0, L1):
    a=t-L0+1; b=t-L1
    a=np.clip(a,0,len(Ps)-1); b=np.clip(b,0,len(Ps)-1)
    s=Ps[a]-Ps[b]; c=Pc[a]-Pc[b]
    return np.where(c>0, s/np.maximum(c,1), np.nan)

def win_std(t, L0, L1):
    a=t-L0+1; b=t-L1
    a=np.clip(a,0,len(Ps)-1); b=np.clip(b,0,len(Ps)-1)
    s=Ps2[a]-Ps2[b]; c=Pc[a]-Pc[b]; m=win_mean(t,L0,L1)
    var=np.where(c>1, s/np.maximum(c,1)-m*m, np.nan)
    return np.sqrt(np.maximum(var,0))

oil=oil.set_index('date')['dcoilwtico'].reindex(all_dates).ffill().bfill().values.astype(np.float32)
st=stores.set_index('store_nbr')
n_st, n_f = len(store_ids), len(families)
static=np.column_stack([
    np.repeat(store_ids,n_f), np.tile(np.arange(n_f),n_st),
    np.repeat(st['type'].astype('category').cat.codes.reindex(store_ids).values,n_f),
    np.repeat(st['cluster'].reindex(store_ids).values,n_f),
    np.repeat(st['city'].astype('category').cat.codes.reindex(store_ids).values,n_f),
    np.repeat(st['state'].astype('category').cat.codes.reindex(store_ids).values,n_f)]).astype(np.float32)
dows=all_dates.dayofweek.values; doms=all_dates.day.values; months=all_dates.month.values
doys=all_dates.dayofyear.values; weeks=all_dates.isocalendar().week.values.astype(int)

def build(times, with_y):
    rows=[]
    for t in times:
        lag16=np.roll(S0,int(16),axis=0)[t] if t>=16 else np.full(S.shape[1],np.nan,np.float32)
        pass
    # vectorised version
    times=np.asarray(times)
    def lag(t,L):
        out=np.full((len(t),S.shape[1]),np.nan,np.float32)
        ok=t>=L
        out[ok]=S0[t[ok]-L]
        return out
    feats=[lag(times,16),lag(times,17),lag(times,21),lag(times,28),
           win_mean(times,16,30),win_mean(times,16,45),win_std(times,16,30),
           PR[times],
           np.tile(pair_mean,(len(times),1)), np.tile(pair_std,(len(times),1)),
           np.tile(pair_zero,(len(times),1))]
    cal=np.column_stack([dows[times],doms[times],months[times],doys[times],weeks[times],
                         oil[times]]).astype(np.float32)
    X=np.concatenate([f.ravel() for f in feats]+[np.tile(cal[:,i],n_st*n_f) for i in range(cal.shape[1])]
                     +[np.tile(static[:,i],len(times)) for i in range(static.shape[1])],axis=0)
    X=X.reshape(len(feats)+cal.shape[1]+static.shape[1], -1).T.astype(np.float32)
    y=S[times].ravel().astype(np.float32) if with_y else None
    return X,y

di=pd.Series(np.arange(len(all_dates)), index=all_dates)
test_start=te['date'].min(); val_start=test_start-pd.Timedelta(days=16)
hist_end=int(di[val_start])
H=S0[:hist_end]; HV=V[:hist_end]
cnt=np.maximum(HV.sum(axis=0),1)
pair_mean=(H.sum(axis=0)/cnt).astype(np.float32)
pair_std=np.sqrt(np.maximum((H*H).sum(axis=0)/cnt - pair_mean**2,0)).astype(np.float32)
pair_zero=((H==0).sum(axis=0)/cnt).astype(np.float32)
print('pair stats', pair_mean.shape, round(time.time()-t0,1),'s', flush=True)
tr_t=np.array([di[d] for d in all_dates if pd.Timestamp('2016-01-01')<=d<val_start])
va_t=np.array([di[d] for d in all_dates if val_start<=d<test_start])
te_t=np.array([di[d] for d in te['date'].unique()])
print('date rows', len(tr_t), len(va_t), len(te_t), round(time.time()-t0,1),'s', flush=True)

for name,times,wy in [('Xtr',tr_t,True),('Xva',va_t,True),('Xte',te_t,False)]:
    X,y=build(times,wy)
    np.save(f'/tmp/store/{name}.npy',X)
    if y is not None: np.save(f'/tmp/store/y{name[1:]}.npy',y)
    print(name, X.shape, round(time.time()-t0,1),'s', flush=True)
te[['id']].to_csv('/tmp/store/test_ids.csv',index=False)
print('done', round(time.time()-t0,1),'s')
