"""Offline boundary test and optional full CLI-to-production site comparison.

Run as python -m src.verify.site_population. Add --run-dir and --reference
for the full check. Reference parquet is indexed by wb_id or has that column.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from src.core.fpv_hierarchy_kernel import evaluate_three_level_hierarchy

def boundary():
    distances=np.array([10,10.25,10.95,np.nextafter(10.95,np.inf),20.95,21.0])
    sample=pd.DataFrame(dict(wb_id=np.arange(len(distances)),wb_type='lake',area_km2=10.,
        specific_yield_kwh_kwp=1600.,ice_days=0.,in_wdpa_i_iv=False,in_wdpa_any_or_ramsar=False,
        dryup_known=True,no_observed_dryup=True,min_to_median_area_ratio=.9,depth_mean_m=10.,
        gust50_ms=20.,wind_downtime_share=0.,road_dist_lower_km=0.,road_dist_upper_km=0.,
        grid_dist_lower_km=0.,grid_dist_upper_km=0.,has_hydropower=False,pop_center_dist_km=distances,
        wacc=.05,capex_usd_kwp=900.,score_ecology=1.,score_maintenance=1.,score_support=1.,
        score_finance=1.,score_province_offset=0.))
    for kwargs,limit in [({},10.95),({'pop_allowance_km':0.},10.),({'pop_threshold_km':20.},20.95)]:
        ev=evaluate_three_level_hierarchy(sample,**kwargs)
        np.testing.assert_array_equal(ev.pass_pop,distances<=limit)
        np.testing.assert_array_equal(ev.L3_gwh>0,distances<=limit)
    return {'boundary_pass':True}

def full(run_dir,reference):
    actual=pd.read_parquet(run_dir/'evaluated_core_lower.parquet').set_index('wb_id')
    ref=pd.read_parquet(reference)
    if 'wb_id' in ref: ref=ref.set_index('wb_id')
    if not (len(actual)==len(ref)==199976 and actual.index.is_unique and ref.index.is_unique):
        raise ValueError('Expected 199,976 distinct water bodies in each input')
    ref=ref.loc[actual.index]
    np.testing.assert_array_equal(actual.pass_pop,ref.pass_pop)
    cols=['L1_gwh','L2_gwh','L25_gwh','L3_gwh']
    np.testing.assert_allclose(actual[cols],ref[cols],rtol=0,atol=1e-9)
    l3=actual.L3_gwh.sum()/1000
    np.testing.assert_allclose(l3,1441.6966951639313,rtol=0,atol=1e-7)
    return dict(sites=len(actual),L3_twh=l3,pass_pop_mismatches=0,
                max_abs_gwh=(actual[cols]-ref[cols]).abs().max().to_dict())

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path)
    ap.add_argument('--reference',type=Path)
    args=ap.parse_args()
    if bool(args.run_dir)!=bool(args.reference):ap.error('Supply both --run-dir and --reference')
    report=boundary()
    if args.run_dir:report.update(full(args.run_dir,args.reference))
    print(json.dumps(report,indent=2))
