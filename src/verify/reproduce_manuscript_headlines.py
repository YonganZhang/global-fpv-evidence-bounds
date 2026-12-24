"""Verify the primary GRIP4 vector and GMWID 2026 release offline."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT=Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0,str(ROOT))
from src.core.llm_score_reconstructor import reconstruct_waterbody_weights
from src.pipeline.fig5 import reproduce
from src.verify.offline_capsule import run

def verify_and_reproduce(data_dir, results_dir, *, include_llm_full=True):
    root=data_dir.parent
    labels=run(root)
    if len(labels)!=169:
        raise AssertionError('Incomplete capsule')
    agg=data_dir/'aggregates'
    def read(name):
        return pd.read_csv(agg/(name+'.csv'))
    checks=[]
    def check(tag,a,b,tol=1e-6):
        np.testing.assert_allclose(a,b,atol=tol,rtol=0,err_msg=tag,equal_nan=False)
        checks.append(tag)
    for file in agg.glob('*.csv'):
        twin=root/'repro_bundle'/file.name
        if twin.exists() and file.read_bytes()!=twin.read_bytes():
            raise AssertionError(file.name+' differs from capsule')
    llm={'skipped':True}
    if include_llm_full:
        _,llm=reconstruct_waterbody_weights(data_dir/'llm_scores',alpha=.5,missing_case='restricted')
        check('site count',llm['waterbodies_reconstructed'],199976,0)
        check('score error',llm['max_score_reconstruction_abs_error'],0,1e-12)
        check('cross-model ecology MAE',llm['ecology_cross_model_mae'],.1394,.0001)
    pairs=pd.read_csv(data_dir/'llm_scores/audit_pairs.csv')
    check('unique audit entities',pairs.entity_id.nunique(),471)
    for row in read('cross_model_icc_v2').itertuples():
        key=dict(ecological='ecology',maintenance='engineering',national='country',provincial='province')[row.dimension]
        a=pairs.loc[pairs.dimension==key,['codex_score','claude_score']].dropna().to_numpy()
        x,y=a.T
        # Two-rater absolute agreement, independent sum/difference formulation.
        sr=np.var(x+y,ddof=1)/2
        se=np.var(x-y,ddof=1)/2
        sc=len(a)*np.mean(x-y)**2/2
        icc=(sr-se)/(sr+se+2*(sc-se)/len(a))
        alpha=1-np.mean((x-y)**2)/(2*np.var(a,ddof=1))
        check(key+' paired agreement',[len(a),icc,alpha],[row.valid_pairs,row.ICC_A1,row.krippendorff_alpha_interval],1e-10)
    keys=['protection','endpoint']
    levels=['L1_TWh','L2_TWh','L25_TWh','L3_TWh']
    g=read('global_summary').set_index(keys).sort_index()
    national=read('country_summary').groupby(keys)[levels].sum()
    check('country conservation',national.loc[g.index],g[levels])
    check('four L3 endpoints',g.L3_TWh,[1014.917200,1287.386406,1441.696695,1777.865952])
    core=g.loc['core']
    hosts=read('host_energy').groupby('endpoint')[['L1','L2','L25','L3']].sum()
    check('host conservation',hosts,core[levels])
    benefits=read('global_benefits_water_demand').set_index('endpoint')
    check('water',benefits.L3_water_saving_known_subset_km3,[26.392782,32.848778])
    check('demand',benefits[['matched_countries','L3_countries_ge10','L3_countries_ge50','L3_countries_ge100']],[[142,44,11,5],[142,52,12,5]])
    s4=read('S4_v2').set_index('ISO')
    country=read('fig4_all_country_benefits')
    check('S4',s4[['lower_ge10','upper_ge10']].sum(),[44,52])
    check('matched countries',len(s4),142)
    for end,target in [('lower',5.7),('upper',7.0)]:
        group=country[country.endpoint==end].set_index('ISO')
        matched=group.dropna(subset=['L3_demand_ratio_pct'])
        if not s4.index.is_unique or not group.index.is_unique or set(matched.index)!=set(s4.index):
            raise ValueError('Country sets differ')
        matched=matched.loc[s4.index]
        check(end+' national generation',matched.L3_generation_twh,s4[end+'_twh'])
        check(end+' derived demand shares',matched.L3_demand_ratio_pct,s4[end+'_pct'])
        check(end+' threshold flags',(matched.L3_demand_ratio_pct>=10).astype(int),s4[end+'_ge10'].astype(int))
        energy=matched.L3_generation_twh.sum()
        check(end+' matched generation',energy,benefits.at[end,'L3_matched_generation_twh'])
        check(end+' aggregate demand share',100*energy/25090,benefits.at[end,'L3_matched_demand_ratio_pct'])
        check(end+' rounded global share',round(100*energy/25090,1),target)
    cond=read('bottleneck_counterfactual_endpoints').query("experiment=='current'").set_index('endpoint').sort_index()
    check('current counterfactual',cond[['L1','L2','A','R']],core[levels])
    curves=read('access_threshold_curves')
    gain=curves.query("experiment=='current' and relaxed=='all' and road_km==20 and population_km==20 and grid_km==25").gain.item()
    check('20 km gain',gain,297.289731)
    attr=read('attribution_shapley_present')
    check('full attribution size',attr.groupby(keys).size(),[14]*4)
    check('full attribution closure',attr.groupby(keys).shapley_TWh.sum(),g.L1_TWh-g.L3_TWh)
    ledger=read('fig2c_shapley_ledger').set_index('constraint')
    check('Shapley ledger',ledger.shapley_TWh,pd.read_csv(root/'repro_bundle/shapley_check.csv').set_index('constraint').loc[ledger.index,'shapley_TWh'])
    for name,n in [('llm_alpha',8),('llm_penalty_and_fin',8),('lcoe_threshold',6)]:
        a=read(name+'_v2')
        check(name+' size',len(a),n)
        check(name+' closure',a.filter(regex='^phi8_').sum(axis=1),a.L2_twh-a.L3_twh)
        ref=a.query("alpha==.5 and missing=='conservative' and finance_score==True and threshold_usd_mwh==100").sort_values('endpoint')
        check(name+' benchmark',ref[['L2_twh','L25_twh','L3_twh']],core[levels[1:]])
        check(name+' benchmark ratios',ref.access_cost,[5.435873,5.478065])
    fish=read('case_check')
    for row in fish.itertuples():
        p=fisher_exact([[row.k,row.n-row.k],[row.other_k,row.other_n-row.other_k]])[1]
        check('Fisher '+row.endpoint+' '+row.pool+' '+row.metric,p/row.two_sided_p,1,1e-8)
    delivery=reproduce(agg,results_dir/'fig5')
    stress=read('S11h_capacity_tiered_delivery').set_index('scenario')
    check('100 km delivery',stress.loc['reference','total_100_twh'],delivery['mean_2090_twh']['km100'])
    check('remote D80',stress.loc['reference','D80_km'],90.738739)
    check('stress settings',stress.index.str.startswith('joint_').sum(),27)
    detail=read('S11h_capacity_tiered_delivery_models').groupby('scenario').total_100_twh
    check('stress model counts',detail.size(),12)
    check('stress energy',detail.mean().loc[stress.index],stress.total_100_twh)
    report=dict(headline_checks_passed=len(checks),headline_checks_total=len(checks),checks=checks,capsule_checks=labels,
        llm=llm,delivery=delivery,core_L3_TWh=core.L3_TWh.to_dict(),water_km3=benefits.L3_water_saving_known_subset_km3.to_dict(),
        countries_ge10=benefits.L3_countries_ge10.to_dict(),matched_share_pct=benefits.L3_matched_demand_ratio_pct.to_dict(),gain20_twh=gain)
    (results_dir/'manuscript_headline_verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--results-dir',type=Path,default=ROOT/'results')
    parser.add_argument('--skip-llm-full',action='store_true')
    args=parser.parse_args()
    rep=verify_and_reproduce(args.data_dir.resolve(),args.results_dir.resolve(),include_llm_full=not args.skip_llm_full)
    print('PASS |',rep['headline_checks_passed'],'repository checks |',len(rep['capsule_checks']),'capsule checks')
