"""Check both references and all fitted models, including the location of grid misses.

OpenBLAS picks its matrix kernels from the CPU, and the kernel fixes the order of summation.
The polynomial fits have absolute errors near 1e-16, so their scores move with that order.
On AVX-512 CPUs every score matches the archive. Elsewhere the polynomial scores must agree
within the two limits below, and the archived CSV files are left as they are.
"""
from fit import *
import gmpy2 as g
from xgboost import Booster

RMSE_ROUNDOFF=4*np.finfo(float).eps
MISS_ROUNDOFF=40    # of 4,097 test points

def clenshaw(theta,points):
    # Same fitted coefficients and inputs, evaluated at 256-bit precision
    # independently from the binary64 Chebyshev design matrix.
    with g.context(g.get_context(),precision=256):
        coeff=list(map(g.mpfr,theta))
        c=coeff[:0:-1]
        for p in points:
            x=4*g.mpfr(float(p))-1
            a=2*x
            b1=b2=0
            for v in c:
                b1,b2=v+a*b1-b2,b1
            yield float(coeff[0]+x*b1-b2)

def verify(j):
    K=2**j
    with np.load(OUT/f'teacher_{j}.npz') as ar:
        p=np.r_[ar['train'],ar['test']]; y=ar['ytest']
        check=DMatrix(ar['train'][:,None],label=ar['ytrain'].astype(float),nthread=1)
        assert np.array_equal(check.get_label(),ar['ytrain'].astype(float).astype('f'))
        test=ar['test']
        constructed=ar['transformer_test']
        with (OUT/'teacher_checks.csv').open() as f:
            ref=next(t for t in csv.DictReader(f) if int(t['K'])==K)
        assert np.all(y>0) and np.all(ar['ytrain']>0)
        assert np.count_nonzero(ar['ytrain'].astype(float)==0)==int(ref['zeros_train_fp64'])
        assert np.count_nonzero(check.get_label()==0)==int(ref['zeros_xgb_train_fp32'])
        # At p=i/8192, (1-p)^K = (8192-i)^K / 8192^K exactly.
        # Divide arbitrary-size integers only once, for final binary64 rounding.
        # Round the exact integer numerator to nearest-even at 64 bits.
        # The denominator is an exact power of two.
        def rounded(i):
            a=(8192-i)**K
            bits=max(0,a.bit_length()-64)
            lead,r=divmod(a,1<<bits)
            if 2*r>(1<<bits) or (2*r==(1<<bits) and lead%2): lead+=1
            return np.ldexp(np.longdouble(lead),bits-13*K)
        powers=np.array([rounded(i) for i in range(4097)])
        assert np.array_equal(powers,y)
        a=score(ar['transformer_test'],y)
        assert a['miss']==int(ref['miss'])==0 and a['max_rel']>0
        for metric in ('rmse','mae','mean_rel','max_rel','max_abs'):
            assert np.isclose(a[metric],float(ref[metric]),rtol=1.e-12,atol=0)
    P=20*depth(K)+9
    extra=[]; subset=[]; poly_errors=[]; pointwise=[]; moved=[]
    small=test<=1/64
    assert int(small.sum())==129 and (y[small]>np.finfo(np.float32).tiny).all()
    for seed in range(SEEDS):
        states=json.loads((OUT/'fits'/f'K{K}_r{seed}.json').read_text())
        with (OUT/'fits'/f'K{K}_r{seed}.csv').open() as f:
            rows={r['model']:r for r in csv.DictReader(f)}
        assert set(rows)==set(MODELS)
        for name in MODELS:
            state=states[name]
            r=rows[name]
            if name=='XGBoost':
                model=Booster()
                model.load_model(bytearray(json.dumps(state['booster']).encode()))
                model.set_param({'nthread':1})
                pred=model.inplace_predict(p[:,None]).astype(float)
                size=sum(len(t.splitlines()) for t in model.get_dump())
            else:
                theta=np.array(state['theta'])
                _,X,s=initialize(name,4*p-1,P,np.random.default_rng(0))
                pred=evaluate(name,theta,X,s)
                size=len(theta)
            assert int(r['scalars'])==size and abs(size-P)<=1
            a=score(pred[-len(y):],y)
            region=score(pred[-len(y):][small],y[small])
            subset.append(dict(K=K,seed=seed,model=name,points=int(small.sum()),
                               min_target=y[small].min(),miss=region['miss'],miss_pct=region['miss_pct']))
            shift=abs(a['miss']-int(r['miss']))
            if shift or not np.isclose(a['rmse'],float(r['rmse']),rtol=1e-8,atol=1e-24):
                assert name=='Polynomial',(K,seed,name)
                assert shift<=MISS_ROUNDOFF and abs(a['rmse']-float(r['rmse']))<=RMSE_ROUNDOFF,(K,seed,name)
                moved.append(shift)
            if name=='Polynomial':
                if K==128:
                    poly_errors.append(abs(pred[-len(y):]-y))
                high=np.fromiter(clenshaw(theta,p[-len(y):]),float)
                b=score(high,y)
                rel=abs(pred[-len(y):].astype(np.longdouble)/y.astype(np.longdouble)-1)
                miss=rel>np.longdouble(1)/20
                near_zero=int(miss[test<1/8].sum())
                tail=int(miss[test>=3/8].sum())
                extra.append(dict(j=j,K=K,seed=seed,miss_pct_fp64=a['miss_pct'],
                                  miss_pct_mpfr=b['miss_pct'],rmse_fp64=a['rmse'],rmse_mpfr=b['rmse'],
                                  left_miss=near_zero,left_total=int((test<1/8).sum()),
                                  right_miss=tail,right_total=int((test>=3/8).sum())))
    if K==128:
        errors=np.asarray(poly_errors)
        assert errors.shape==(10,4097)
        pointwise=[dict(p=t,F_K=y[i],tolerance=y[i]/20,transformer_abs=abs(constructed[i]-y[i]),
                        polynomial_mean_abs=errors[:,i].mean(),polynomial_min_abs=errors[:,i].min(),
                        polynomial_max_abs=errors[:,i].max(),polynomial_misses=int((errors[:,i]>y[i]/20).sum()))
                   for i,t in enumerate(test)]
    print('Verified K =',K,flush=True)
    return extra,subset,pointwise,moved

if __name__=='__main__':
    with mp.Pool(int(os.getenv('JOBS',6))) as pool:
        out=pool.map(verify,range(1,13))
    extra,subset,pointwise,moved=([r for part in col for r in part] for col in zip(*out))
    if moved:
        print(f'{len(moved)} of 120 polynomial fits differ from the archive by roundoff on this CPU '
              f'(at most {max(moved)} of 4,097 test points). All other scores match. Archived CSV files kept.')
    else:
        save(OUT/'polynomial_precision.csv',extra)
        save(OUT/'subset_scores.csv',subset)
        save(OUT/'pointwise_128.csv',pointwise)
        print('All 840 scores match the archive.')
