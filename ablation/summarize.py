"""Check stored fits and produce paired summaries of relative-error misses."""
from fit_relative import (OUT, MODELS, SEEDS, depth, save, score, weights, initialize, evaluate)
import csv
import json
from pathlib import Path
import numpy as np
from xgboost import Booster, DMatrix

ROOT = Path(__file__).resolve().parent
LD = np.longdouble
def by_key(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    table = {(int(r["K"]), r["model"], int(r["seed"])): r for r in rows}
    assert len(table) == len(rows) == 840
    return table

def precision():
    records = []
    for j in range(1, 13):
        with np.load(OUT / f"teacher_{j}.npz") as data:
            p, y = data['train'], data['ytrain']
            w = weights(y)
        assert len(p) == 4096 and np.all(w > 0)
        assert np.isclose(w.mean(), 1, atol=1e-17, rtol=0)
        # Check the actual stored XGBoost inputs at each exponent.
        dm = DMatrix(p[:,None],label=y.astype(float),weight=w.astype('f'),nthread=1)
        assert np.array_equal(dm.get_weight(), w.astype('f'))
        assert np.array_equal(dm.get_label(), y.astype(float).astype('f'))
        rec = dict(K=2**j, n=len(y), min_y=y.min(),
                   effective_n=w.sum()**2/(w@w), largest_share=w.max()/w.sum(),
                   mass_last_16=w[-16:].sum()/w.sum())
        for suffix, dtype in [('64',np.float64), ('32',np.float32)]:
            stored_y = y.astype(float).astype(dtype)
            stored_w = w.astype(dtype).astype(LD)
            rec['zero_labels_'+suffix] = np.count_nonzero(stored_y == 0)
            rec['zero_weights_'+suffix] = np.count_nonzero(stored_w == 0)
            rec['positive_both_'+suffix] = np.count_nonzero((stored_y>0)&(stored_w>0))
            rec['effective_n_'+suffix] = stored_w.sum()**2/(stored_w@stored_w)
            rec['mass_on_zero_labels_'+suffix] = stored_w[stored_y==0].sum()/stored_w.sum()
        records.append(rec)
    save(ROOT / 'weight_diagnostics.csv', records)
    return records

def verify_fits(rows):
    checks = []
    for j in range(1, 13):
        K = 2**j
        P = 20*depth(K)+9
        with np.load(OUT/f'teacher_{j}.npz') as ar:
            x = np.r_[ar['train'], ar['test']]
            y = ar['ytest']
            yt = ar['ytrain']
            teacher = ar['transformer_test']
        assert len(y)==4097 and (y>0).all()
        assert score(teacher,y)['miss']==0
        features = {model: initialize(model,4*x-1,P,np.random.default_rng(0))[1:]
                    for model in MODELS if model!='XGBoost'}
        for seed in range(SEEDS):
            states = json.loads((OUT/'relative_fits'/f'K{K}_r{seed}.json').read_text())
            for model in MODELS:
                state = states[model]
                row = rows[(K, model, seed)]
                if model == 'XGBoost':
                    bst = Booster()
                    bst.load_model(bytearray(json.dumps(state['booster']).encode()))
                    bst.set_param({'nthread': 1})
                    pred = bst.inplace_predict(x[:,None]).astype(float)
                    sizes = [len(t.splitlines()) for t in bst.get_dump()]
                    assert len(sizes)==3 and sum(sizes) <= P
                    assert [(n+1)//2 for n in sizes] == list(map(int,row['leaves'].split()))
                    count = sum(sizes)
                else:
                    count = len(state['theta'])
                    assert abs(count-P)<=1
                    pred = evaluate(model, np.array(state['theta']), *features[model])
                assert count == int(row['scalars'])
                test = pred[-len(y):]
                scored = score(test,y)
                assert scored['miss'] == int(row['miss'])
                for key in ('rmse','mae','max_rel','mean_rel'):
                    assert np.isclose(scored[key],LD(row[key]),rtol=1e-12,atol=0)
                # A diagnostic restricted to the same 129 points as Appendix B.5.
                sub = score(test[:129], y[:129])
                assert x[-len(y)+128] == 1/64
                # Independent long-double check of the fitted relative loss.
                trainrel = pred[:len(yt)].astype(LD)/yt - 1
                testrel = test.astype(LD)/y - 1
                checks.append(dict(K=K,model=model,seed=seed,scalars=count,
                    train_relative_rmse=np.sqrt(np.mean(trainrel**2)),
                    test_relative_rmse=np.sqrt(np.mean(testrel**2)),
                    test_prefix_miss_pct=sub['miss_pct'],test_prefix_count=129))
    save(ROOT/'verified_scores.csv',checks)

def summarize():
    old = by_key(OUT/'mse_runs.csv')
    new = by_key(OUT/'relative_runs.csv')
    assert old.keys() == new.keys()
    verify_fits(new)
    output, per_fit, grid = [], [], []
    for j in range(1,13):
        K = 2**j
        P = 20*depth(K)+9
        col = dict(K=K,P=P)
        for model in MODELS:
            keys = [(K,model,i) for i in range(SEEDS)]
            a,b = (np.array([float(dataset[k]['miss_pct']) for k in keys]) for dataset in [old,new])
            sizes = np.array([int(new[k]['scalars']) for k in keys])
            for k,left,right in zip(keys,a,b):
                per_fit.append(dict(K=K,model=model,seed=k[-1],P=P,
                    mse_scalars=old[k]['scalars'],relative_scalars=new[k]['scalars'],
                    mse_miss_pct=left,relative_miss_pct=right,delta_pp=right-left,
                    mse_misses=old[k]['miss'],relative_misses=new[k]['miss'],
                    mse_rmse=old[k]['rmse'],relative_rmse_absolute_scale=new[k]['rmse'],
                    relative_tree_leaves=new[k]['leaves']))
            delta = b-a
            output.append(dict(K=K,P=P,model=model,runs=SEEDS,
                mse_scalars=old[keys[0]]['scalars'],relative_min_scalars=sizes.min(),
                relative_mean_scalars=sizes.mean(),relative_max_scalars=sizes.max(),
                mse_mean_miss_pct=a.mean(),mse_sd=a.std(ddof=1),
                relative_mean_miss_pct=b.mean(),relative_sd=b.std(ddof=1),
                mean_delta_pp=delta.mean(),sd_delta_pp=delta.std(ddof=1),
                improved=np.sum(delta<0),tied=np.sum(delta==0),worse=np.sum(delta>0),
                mse_grid_passes=np.sum(a==0),relative_grid_passes=np.sum(b==0)))
            col[model] = f'{b.mean():.2f} ± {b.std(ddof=1):.2f}'
        col["Transformer"] = "0"
        grid.append(col)
    save(ROOT/'paired_summary.csv',output)
    save(ROOT/'paired_runs.csv',per_fit)
    save(ROOT/'table.csv',grid)
    print('Verified and paired',len(per_fit),'fits.',flush=True)
    for key in ('mse_grid_passes','relative_grid_passes','improved','tied','worse'):
        print(key, sum(int(row[key]) for row in output))

if __name__ == '__main__':
    precision()
    summarize()
