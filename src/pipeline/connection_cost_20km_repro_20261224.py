"""Recompute continuous and newly unlocked connection costs from the staged archives.

Run with --outputs pointing at the archive containing v117, constraints20261030,
futurewindows20261103 and both December distance releases. No project imports.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

CURRENT="current_reference__current__POWER_2019_2023__current_inventory.parquet"
CRF=.08/(1-1.08**-25)

def inputs(root):
    inv=pd.read_parquet(root/'v117/data/fpv_reference_inventory_v117.parquet').set_index('wb_id')
    assert inv.index.is_unique and len(inv)==199976
    for file,col in [('2026-12-06-grid-plant-validation/gmwid-distances.parquet','2026_gmwid_line'),
                     ('2026-12-20-vector-road-upgrade/grip4-vector-distances.parquet','road_vec_all_km'),
                     ('futurewindows20261103/population/cache/distances_km.parquet','landscan')]:
        a=pd.read_parquet(root/file,columns=['wb_id',col]).set_index('wb_id')
        assert a.index.is_unique and set(a.index)==set(inv.index)
        inv[col]=a[col]
    assert np.array_equal(inv.landscan<=10.95,inv.within_10km_population_center)
    return inv

def partition(root,inv,endpoint,protection='core'):
    q=pd.read_parquet(root/'constraints20261030/full_scenario/waterbody_partitions'/CURRENT,
        filters=[('protection','==',protection),('endpoint','==',endpoint),('missing_case','==','restricted')]).set_index('wb_id')
    assert len(q)==len(inv) and q.index.is_unique
    return q.loc[inv.index]

def distances(inv,route,end):
    lo=end=='lower'
    if route=='I':
        road=inv['grip_road_distance_'+('upper' if lo else 'lower')+'_bound_km_v115'].to_numpy(float)
        line=inv['osm_powerline_sample_distance_km_v115' if lo else 'osm_powerline_distance_lower_bound_km_v115'].to_numpy(float)
    elif route=='II':
        road=inv.road_vec_all_km.to_numpy(float)
        line=np.maximum(inv['2026_gmwid_line'].to_numpy(float)-(0 if lo else 2.5),0)
    else: raise ValueError(route)
    assert np.isfinite(road).all() and np.isfinite(line).all()
    return road,np.where(inv.grand_hydropower_evidence.fillna(False),0,line),inv.landscan.to_numpy(float)

def evaluate(root,out):
    inv=inputs(root)
    res=inv.wb_type.eq('reservoir').to_numpy()
    rows=[]; detail=[]
    for end in ('lower','upper'):
        t=partition(root,inv,end)
        cost=t.adjusted_cost_usd_mwh.to_numpy(float)
        usable=(t.L2_gwh*t.development_area_fraction*(1-t.wind_downtime_share.astype(float))).to_numpy()*1000
        eligible=(usable>0)&t.depth_pass.to_numpy(bool)&t.wind_structural_pass.to_numpy(bool)&(cost<=100)
        for route in ('I','II'):
            r,g,p=distances(inv,route,end)
            added=np.divide(CRF*(500000*r+300000*g),usable,out=np.full(len(inv),np.inf),where=usable>0)
            total=cost+added
            binary=eligible&(r<=10)&(g<=25)&(p<=10.95)
            if route=='I':
                np.testing.assert_allclose(usable*binary/1000,t.L3_gwh,atol=1e-9,rtol=0)
            near=(r<=20)&(g<=25)
            strict=near&(p<=20.95)
            new=eligible&strict&~binary
            only_pop=new&(r<=10)
            assert np.all(p[only_pop]>10.95)
            masks={'full':eligible,'new':new,'new_excluding_pop_only':new&~only_pop,'pop_only':only_pop}
            for label,sel in masks.items():
                for limit in ([75,100,125] if label=='full' else [100]):
                    ok=sel&(total<=limit)
                    def energy(m):return float(usable[m].sum()/1e6)
                    rows.append(dict(route=route,endpoint=end,sample=label,cutoff=limit,
                        eligible_twh=energy(sel),passing_twh=energy(ok),energy_pct=100*energy(ok)/energy(sel),
                        n=sel.sum(),passing_n=ok.sum(),site_pct=100*ok.sum()/sel.sum(),
                        reservoir_pct=100*energy(ok&res)/energy(ok),road20_grid25_pct=100*energy(ok&near)/energy(ok),
                        road20_grid25_pop20_pct=100*energy(ok&strict)/energy(ok),
                        median_added_all=np.median(added[sel]),median_added_passing=np.median(added[ok])))
            detail.append(pd.DataFrame(dict(wb_id=inv.index,route=route,endpoint=end,annual_mwh=usable,
                reservoir=res,hydro=inv.grand_hydropower_evidence.fillna(False),road_km=r,effective_grid_km=g,
                pop_km=p,base_usd_mwh=cost,added_usd_mwh=added,total_usd_mwh=total,baseline=binary,
                new20=new,pop_only=only_pop,passes100=total<=100)).loc[eligible])
    results=pd.DataFrame(rows)
    full=results.query('route=="II" and endpoint=="lower" and sample=="full" and cutoff==100').iloc[0]
    np.testing.assert_allclose([full.road20_grid25_pct,full.passing_twh],[83.92770,2309.85859],rtol=0,atol=1e-5)
    out.mkdir(parents=True,exist_ok=True)
    results.to_csv(out/'connection_cost.csv',index=False)
    pd.concat(detail).to_parquet(out/'connection_cost_sites.parquet',index=False)
    print(results.to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.outputs,args.out)
