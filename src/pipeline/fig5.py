"""Reconstruct five delivery trajectories from the bundled model increments."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def reproduce(aggregates, output):
    t=pd.read_csv(aggregates/'transmission.csv')
    key=['model','experiment','year']
    if len(t)!=85 or t.duplicated(key).any():
        raise ValueError('Expected one current and 84 distinct projected rows')
    t['feeders']=t.static+t.feeder_available*((t.year-2020)/70)
    tiers=['static','feeders','km20','km50','km100']
    for k in [20,50,100]:
        t[f'km{k}']=t.feeders+t[f'extra_{k}']
    if (np.diff(t[tiers+['L25']].to_numpy(),axis=1)<-1e-7).any():
        raise ValueError('Tier nesting failed')
    late=t.query('year==2090').set_index(key).sort_index()
    physical=pd.read_csv(aggregates/'trajectories_models.csv').query('year==2090').set_index(key).sort_index()
    if len(late)!=12 or not late.index.equals(physical.index):
        raise ValueError('Invalid model join')
    cols=['static_local_L3','local_feeder_sat_allin100']+[f'delivery_{k}km_allin100' for k in [20,50,100]]
    np.testing.assert_allclose(late[tiers],physical[cols],atol=1e-6,rtol=0)
    bins=pd.read_csv(aggregates/'remote_bins.csv')
    for k in [20,50,100]:
        amounts=bins[bins.upper<=k].groupby(key).remote_twh.sum()
        np.testing.assert_allclose(amounts.reindex(late.index),late[f'extra_{k}'],atol=1e-6,rtol=0)
    mean=late[tiers].mean()
    np.testing.assert_allclose(mean[['static','feeders','km50','km100']],[1669.061,1929.715,2717.756,3018.345],atol=.00051,rtol=0)
    report=dict(rows=len(t),mean_2090_twh=mean.to_dict(),strict_100_twh=float((late.km100-late.static+late.static_strict).mean()))
    output.mkdir(parents=True,exist_ok=True)
    t.to_csv(output/'fig5_trajectories.csv',index=False)
    (output/'fig5_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregates',type=Path,default=Path('data/aggregates'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(reproduce(args.aggregates,args.output),indent=2))
