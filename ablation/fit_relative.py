"""Refit F_K(p) = (1-p)^K with mean-one inverse-square weights. Pure NumPy reverse-mode derivatives and Adam.
Use the bundled data/teacher_*.npz. See README for the model dictionary, checks and seeds."""
import os
for nm in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[nm]='1'
import json, time, csv, sys, multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.special import expit
from math import ceil, log2
OUT=Path(__file__).resolve().parent/'data'
if np.finfo(np.longdouble).nmant!=63 or np.finfo(np.longdouble).minexp > -8192:
    raise RuntimeError('Use x86-64 Linux with 80-bit extended precision np.longdouble.')
def depth(K):
    return ceil(log2(1+log2(100*K)))

def weights(yr):
    y=yr.astype(np.longdouble)
    assert np.all(y>0)
    w=(np.min(y)/y)**2
    assert np.all(w>0)
    return w/w.mean()
from numpy.polynomial.chebyshev import chebvander
from xgboost import DMatrix, train

MODELS=['ReLU','KAN','Polynomial','Rational','Spline','XGBoost','Swish']
SEEDS=10
STEPS=4096
BATCH=256
LR=0.01
ADAM_EPS=1.e-8
def basis(x,m,deriv=False):
    """Uniform cardinal cubic basis on [-1,1], m coefficients, m-3 spans.
    Four nonzero basis functions per point. Constant extension for the KAN."""
    r=(m-3)/2
    a=np.clip((x+1)*r,0,m-3)
    i=np.minimum(a.astype(np.int64),m-4)
    u=a-i
    v=1-u
    b=np.stack((v**3,4-6*u*u+3*u**3,4-6*v*v+3*v**3,u**3),axis=-1)/6.
    idx=i[...,None]+np.arange(4)
    if deriv:
        db=np.stack((-v*v,3*u*u-4*u,4*v-3*v*v,u*u),axis=-1)
        return idx,b,db*((r/2)*(np.abs(x)<1))[...,None]
    return idx,b
def design(x,m):
    i,b=basis(x,m)
    mat=np.zeros((len(x),m))
    mat[np.arange(len(x))[:,None],i]=b
    return mat
def initialize(name,x,P,rng):
    """Return model parameters, train/test features, architecture descriptor."""
    if name in ('ReLU','Swish'):
        w=round((P-2)/3)
        slopes=rng.choice([-1.,1.],w)*rng.uniform(.5,2.,w)
        bias=-slopes*rng.uniform(-1.,1.,w)
        weights=rng.normal(0,.2/np.sqrt(w),w)
        return np.r_[slopes,bias,weights,rng.normal(0,.05,2)],x,w
    if name=='KAN':
        ma=(P-1+7)//8
        mb=(P-1)//8
        assert 4*(ma+mb)+1==P
        return rng.normal(0,.15,P),design(x,ma),(ma,mb)
    if name=='Spline':
        return rng.normal(0,.15,P),design(x,P),P
    if name=='Polynomial':
        return rng.normal(0,.15/np.sqrt(P),P),chebvander(x,P-1),P
    if name=='Rational':
        h=(P+1)//2
        return rng.normal(0,.15/np.sqrt(h),P),chebvander(x,h-1),h
    raise KeyError(name)

def evaluate(name,w,X,shape,y=None,weight=1.):
    """Return output, and if y is provided, d(weighted mean squared loss)/dw."""
    if name in ('ReLU','Swish'):
        m=shape
        a,b,c=w[:m],w[m:2*m],w[2*m:3*m]
        z=X[:,None]*a+b
        if name=='ReLU':
            f=np.maximum(0.,z)
        else:
            sig=expit(z)
            f=sig*z
        pred=f@c+w[-2]*X+w[-1]
        if y is None: return pred
        d=(2./len(y))*weight*(pred-y)
        df=(z>0) if name=='ReLU' else sig+f*(1-sig)
        g=df*(d[:,None]*c)
        grad=np.empty_like(w)
        grad[:m]=X@g
        grad[m:2*m]=g.sum(0)
        grad[2*m:3*m]=d@f
        grad[-2:]=d@X,d.sum()
    elif name=='KAN':
        ma,mb=shape
        u=X@w[:4*ma].reshape(ma,4)
        I,B,D=basis(u,mb,True)
        I+=np.arange(4)[None,:,None]*mb
        coeff=w[4*ma:-1][I]
        pred=(coeff*B).sum((1,2))+w[-1]
        if y is None: return pred
        d=(2./len(y))*weight*(pred-y)
        grad=np.empty_like(w)
        grad[:4*ma]=(X.T@(d[:,None]*(coeff*D).sum(2))).ravel()
        grad[4*ma:-1]=np.bincount(I.ravel(),(d[:,None,None]*B).ravel(),minlength=4*mb)
        grad[-1]=d.sum()
    elif name=='Rational':
        h=shape
        q=X[:,:h-1]@w[h:]
        rec=1/(1+q*q)
        pred=(X@w[:h])*rec
        if y is None: return pred
        d=(2./len(y))*weight*(pred-y)*rec
        grad=np.empty_like(w)
        grad[:h]=d@X
        grad[h:]=(-2*d*pred*q)@X[:,:h-1]
    elif name in ('Spline','Polynomial'):
        pred=X@w
        if y is None:return pred
        grad=((2./len(y))*weight*(pred-y))@X
    else:
        raise KeyError(name)
    return pred,grad

def check_gradients():
    rng=np.random.default_rng(77)
    x=rng.uniform(-1,1,39)
    y=rng.uniform(0,1,len(x))
    omega=0.1+np.arange(len(x))/len(x)
    for P in [89,109]:
        for name in MODELS:
            if name=='XGBoost': continue
            w,X,s=initialize(name,x,P,rng)
            p,g=evaluate(name,w,X,s,y,omega)
            def loss(w):return np.mean(omega*(evaluate(name,w,X,s)-y)**2)
            h=1e-6
            fd=np.array([(loss(w+dv)-loss(w-dv))/(2*h) for dv in h*np.eye(w.size)])
            print('gradient check',P,name,np.max(abs(fd-g)),flush=True)
            assert np.allclose(fd,g,atol=2e-7,rtol=1e-5)
            if name in ['Spline','KAN']:
                assert np.allclose(X.sum(1),1.)

def batches(seed,N):
    return np.random.default_rng(1000+seed).integers(N,size=(STEPS,BATCH),dtype=np.int32)

def adam(name,P,p,y,seed,ids,weight):
    rng=np.random.default_rng(100+seed)
    w,X,s=initialize(name,4*p-1,P,rng)
    u=np.zeros_like(w); v=np.zeros_like(w)
    rate=1e-5+(LR-1e-5)*(1+np.cos(np.pi*np.arange(STEPS)/(STEPS-1)))/2
    for t,idx in enumerate(ids,1):
        _,grad=evaluate(name,w,X[idx],s,y[idx],weight[idx])
        u*=.9;u+=.1*grad
        v*=.999;v+=.001*(grad*grad)
        w-= (rate[t-1]/(1-.9**t))*u/(np.sqrt(v/(1-.999**t))+ADAM_EPS)
    return evaluate(name,w,X,s),len(w),dict(shape=s,theta=w.tolist())

def boost(P,p,y,seed,weight):
    # Ensemble of 3 loss-guided trees. Fixed zero intercept, one stored
    # real per split threshold and per leaf. Grow specific caps by round.
    caps=[16,15,15] if P==89 else [19,19,18]
    assert 2*sum(caps)-3==P
    pars=dict(objective='reg:squarederror',tree_method='hist',grow_policy='lossguide',
              max_bin=4096,max_depth=0,eta=.8,base_score=0.,reg_lambda=0.,reg_alpha=0.,
              min_child_weight=1,subsample=.8,nthread=1,verbosity=0)
    model=None
    data=DMatrix(p[:len(y),None],label=y,weight=weight,nthread=1)
    for k,cap in enumerate(caps):
        model=train(dict(pars,max_leaves=cap,seed=10000+3*seed+k),data,
                    num_boost_round=1,xgb_model=model)
    trees=[json.loads(x) for x in model.get_dump(dump_format='json')]
    def leaves(t):
        return 1 if 'leaf' in t else sum(map(leaves,t['children']))
    assert len(trees)==3
    sizes=list(map(leaves,trees))
    pred=model.inplace_predict(p[:,None]).astype(float)
    return pred,2*sum(sizes)-3,dict(shape=sizes,booster=json.loads(model.save_raw(raw_format='json')))

def score(pred,y):
    # Long-double ratios preserve the subnormal target values and avoid
    # overflow; no epsilon in the denominator and no clipping of predictions.
    assert np.isfinite(pred).all() and np.all(y>0)
    rel=abs(pred.astype(np.longdouble)/y.astype(np.longdouble)-1)
    assert np.isfinite(rel).all()
    err=pred-y
    miss=int((rel>np.longdouble(1)/20).sum())
    return dict(rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),max_abs=np.max(abs(err)),
                max_rel=np.max(rel),mean_rel=np.mean(rel),miss=miss,miss_pct=100*miss/len(y),
                pass_grid=int(miss==0),mean_log10_1p_rel=np.log1p(rel).mean()/np.log(np.longdouble(10)))
def run(job):
    j,seed=job
    t0=time.monotonic()
    K=2**j;P=20*depth(K)+9
    with np.load(OUT/f'teacher_{j}.npz') as ar:
        p=np.r_[ar['train'],ar['test']]
        positive_train=ar['ytrain']
        # Same training precision at all K. Scoring always uses wide targets.
        y=positive_train.astype(float); test=ar['ytest']
    N=len(y)
    omega=weights(positive_train)
    ids=batches(seed,N)
    states={}; rows=[]
    for name in MODELS:
        if name=='XGBoost':
            pred,count,state=boost(P,p,y,seed,omega.astype(np.float32))
        else:
            pred,count,state=adam(name,P,p,y,seed,ids,omega.astype(np.float64))
        states[name]=state
        rows.append(dict(j=j,K=K,seed=seed,model=name,P=P,scalars=count,leaves=" ".join(map(str,state["shape"])) if name=="XGBoost" else "",
                         train_rmse=np.sqrt(np.mean((pred[:N]-positive_train)**2)),**score(pred[N:],test)))
    stem=OUT/'relative_fits'/f'K{K}_r{seed}'
    stem.with_suffix('.json').write_text(json.dumps(states,allow_nan=False,separators=(',',':')))
    save(stem.with_suffix('.csv'),rows)
    print('K',K,'seed',seed,'seconds',round(time.monotonic()-t0,2),'counts',[r['scalars'] for r in rows],flush=True)
    return rows
def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    check_gradients()
    if '--check' in sys.argv:
        sys.exit()
    (OUT/'relative_fits').mkdir(exist_ok=True)
    jobs=[(j,seed) for seed in range(SEEDS) for j in range(1,13)]
    if '--smoke' in sys.argv: jobs=[(1,0),(10,0)]
    with mp.Pool(int(os.getenv('JOBS',6))) as pool:
        runs=list(pool.imap(run,jobs))
    if '--smoke' not in sys.argv:
        save(OUT/'relative_runs.csv',[r for rows in runs for r in rows])
