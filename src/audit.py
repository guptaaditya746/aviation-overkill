"""Independently verify a completed Kaggle run from its saved arrays."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def verify():
    root=next(Path('/kaggle/input').rglob("reports/selection.json")).parents[1]
    result=json.loads((root/"reports/selection.json").read_text())
    target=result["selected"]
    with np.load(root/"backtesting/oof.npz",allow_pickle=False) as f:
        ids=f['origins'].tolist()
        scores=np.abs(f["predictions"]-f["truth"][:,None]).mean(-1)
        names=f['methods'].tolist()
    assert ids==list(range(144,181,4)) and scores.shape==(10,len(names))
    assert np.isclose(scores[:,names.index(target)].mean(),result["mae"])
    assert np.isclose(scores[:,names.index('ets')].mean(),result["ets"])
    for t in ids+[216]:
        meta=json.loads((root/f'ensembles/origin_{t}.json').read_text())
        assert all(o+36<=t for o in meta['prior'])
    selected=pd.read_csv(root/'submissions'/(target+'.csv'))
    sample=pd.read_csv('/kaggle/input/competitions/aviation-forecasting-challenge/df_sample.csv')
    assert list(sample)==list(selected) and sample.id.equals(selected.id)
    assert np.isfinite(selected.iloc[:,1]).all() and (selected.iloc[:,1]>=0).all()
    pd.testing.assert_frame_equal(pd.read_csv(root.parent/'submission.csv'),selected)
    paths=np.load(root/'simulations/paths.npy',mmap_mode='r')
    assert paths.shape==(50000,36) and np.isfinite(paths).all()
    if target=='simulation_median':
        np.testing.assert_allclose(np.median(paths,0),selected.iloc[:,1],rtol=1e-10)
    fits=pd.read_csv(root/'experiments/fits.csv',keep_default_na=False)
    assert not fits.duplicated(['id','origin']).any()
    assert fits.id.nunique()==2000
    assert set(fits[fits.error==''].method)==set(fits.method)
    assert (fits[fits.origin==216].mae=='').all()
    candidates=list((root/'submissions').glob('*.csv'))
    assert 3<=len(candidates)<=5
    info=dict(configurations=fits.id.nunique(),fits=len(fits),failed=int((fits.error!='').sum()),
        methods=fits.method.nunique(),outer_strategies=len(names),selected=target,
        candidates=len(candidates),origins=len(ids),horizon=len(selected),simulations=len(paths))
    Path('/kaggle/working/verification.json').write_text(json.dumps(info,indent=2))
    print("verified",info,flush=True)
