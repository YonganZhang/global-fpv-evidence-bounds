"""Validate the packaged release or recompute all 41 records from staged inputs.

python -m src.analysis.cross_sensitivity_d_economic
python -m src.analysis.cross_sensitivity_d_economic --outputs ARCHIVE --road-table MEIJER_S6.csv --out RESULTS

ARCHIVE has the layout documented by connection_cost_20km_repro_20261224,
including both futurewindows20261103 batches and their population gates.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

ROOT=Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0,str(ROOT))
from src.core.fpv_hierarchy_kernel import compute_shapley_losses, LANDSCAN_ALLOWANCE_KM
from src.pipeline.connection_cost_20km_repro_20261224 import inputs, partition, distances

aggregate=ROOT/'data/legacy_2016_raster'
llm=ROOT/'data/llm_scores'
stem='cross_sensitivity_d_economic'
econ=pd.read_csv(aggregate/'country_cost_trajectories_wacc_learning.csv').query('scenario=="present" and year==2020').set_index('ISO3')
CUTOFF=100.
MAX_GRID_SAMPLE_SPACING_KM=5.

def match(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)

def annuity_sums(rate):
    t=np.arange(1,26,dtype=float)
    discount=(1+np.asarray(rate,float)[...,None])**-t
    return discount.sum(-1),(.995**(t-1)*discount).sum(-1)

def shp(l2,t,access,ok,dev,l3):
    active=l2>0
    names=['depth','wind_structural','road','grid','population','cost','development_area','wind_downtime']
    values=[t.depth_pass,t.wind_structural_pass,*access,ok,dev,1-t.wind_downtime_share.to_numpy(float)]
    phi=compute_shapley_losses(l2[active],{n:np.asarray(v)[active] for n,v in zip(names,values)})
    match(sum(phi.values()),l2.sum()-l3)
    rg=phi['road']+phi['grid']
    a=rg+phi['population']
    c=phi['cost']
    return dict(**{'phi8_'+n:v for n,v in phi.items()},access_loss=a,road_grid_loss=rg,
                cost_loss=c,access_cost=a/c,road_grid_cost=rg/c)

def pieces(t):
    return dict(l2=t.L2_gwh.to_numpy(),tech=(t.depth_pass&t.wind_structural_pass).to_numpy(bool),
                ok=t.adjusted_cost_usd_mwh.to_numpy()<=CUTOFF,
                w=t.development_area_fraction.to_numpy()*(1-t.wind_downtime_share.to_numpy(float)))

def baseline(root,inv):
    for endpoint in ['lower','upper']:
        t=partition(root,inv,endpoint)
        road,grid,pop=distances(inv,'I',endpoint)
        v=pieces(t)
        v.update(road=road<=10,grid=grid<=25,pop=pop<=10+LANDSCAN_ALLOWANCE_KM)
        match(v['l2']*v['tech']*v['w']*v['ok']*v['road']*v['grid']*v['pop'],t.L3_gwh)
        yield endpoint,t,v

def future(inv,checks,root,road_table):
    tab=pd.read_csv(road_table).set_index('ISO3')
    paces={'bau':1.,'x2':2.,'x2.5':2.5,'x3':3.,'x10':10.}
    rows=[]
    u,v,_=distances(inv,'I','lower')
    l,k,_=distances(inv,'I','upper')
    def prob(a,b,d):
        return np.clip(np.divide(d-b,a-b,out=(a<=d).astype(float),where=a>b),0,1)
    p0=prob(u,l,10)*prob(v,k,25)
    for name in ['.','b_ssp245_ssp370']:
        batch=root/'futurewindows20261103'/name
        gate=pd.read_parquet(batch/'population/population_gate.parquet',filters=[('year','==',2090)])
        for path in sorted((batch/'constraints/full_scenario/waterbody_partitions').glob('*__ssp*__2081_2100__central.parquet')):
            model,experiment,_,_=path.stem.split('__')
            ssp=experiment[:4].upper()
            sel=[('endpoint','==','lower'),('protection','==','core'),('missing_case','==','restricted')]
            part=pd.read_parquet(path,filters=sel).set_index('wb_id').loc[inv.index]
            p=gate[gate.ssp==ssp].set_index('wb_id').loc[inv.index,'future_pass_delta_method'].to_numpy(bool)
            x=pieces(part)
            B=x['l2']*x['tech']*x['ok']*x['w']*p/1000
            static=B[(u<=10)&(v<=25)].sum()
            match(static,part.L3_gwh.sum()/1000)
            rate=((tab[ssp]-tab.present_km)/(35*tab.present_km)).clip(lower=0)
            world=max(0.,(tab[ssp].sum()-tab.present_km.sum())/(35*tab.present_km.sum()))
            rr=inv.country_iso3_v117.map(rate).fillna(world).to_numpy(float)
            for name_rate,m in paces.items():
                gr=1+m*rr*70
                gg=(77.1+m*69)/77.1
                cases={'expected':static+(B*(prob(u,l,10*gr)*prob(v,k,25*gg)-p0)).sum(),
                       'bound':B[(u/gr<=10)&(v/gg<=25)].sum(),
                       'conservative':B[(l/gr+(u-l)<=10)&(k/gg+(v-k)<=25)].sum()}
                for rule,value in cases.items():
                    rows.append(dict(model=model,experiment=experiment,mid_year=2090,rate=name_rate,
                                     distance_rule=rule,R=static,L3=value))
    t=pd.DataFrame(rows)
    t['mult']=t.rate.map(paces)
    assert len(t)==180 and not t.duplicated(['experiment','model','mult','distance_rule']).any()
    assert t.experiment.nunique()==4 and t.model.nunique()==3 and t.mid_year.eq(2090).all()
    cf=pd.read_csv(aggregate/'bottleneck_counterfactual.csv')
    cur,=cf[cf.experiment=='current'].R
    hist=cf[cf.experiment=='historical'].set_index('model').R
    t['gain_raw']=t.L3-t.R
    t['factor']=cur/t.model.map(hist)
    t['gain_anchored']=t.gain_raw*t.factor
    assert t.gain_raw.ge(0).all() and t.factor.notna().all()
    assert (t.sort_values('mult').groupby(['model','experiment','distance_rule']).gain_raw.diff().dropna()>=-1e-9).all()
    release=pd.read_csv(aggregate/'infrastructure_growth.csv')
    release=release.query('mid_year==2090 and effectiveness=="full" and road_after_2050=="continue"')
    a=t.merge(release,on=['model','experiment','rate','distance_rule'],validate='one_to_one',suffixes=('','_old'))
    assert len(a)==72
    match(a.L3,a.L3_old,1e-6)
    match(a.R,a.R_old,1e-6)
    checks['max_abs_error_vs_72_released_1x_2x_L3']=float(abs(a.L3-a.L3_old).max())
    old=pd.read_csv(aggregate/'infrastructure_multiples_v18.csv').query('mid_year==2090').copy()
    old['gain']=(old.L3-old.R)*cur/old.model.map(hist)
    b=t[t.distance_rule=='expected'].merge(old,on=['model','experiment','mult'],validate='one_to_one',suffixes=('','_prev'))
    assert len(b)==60
    match(b.gain_anchored,b.gain)
    match(b.L3,b.L3_prev)
    checks['max_abs_error_vs_60_recomputed_primary_anchored']=float(abs(b.gain_anchored-b.gain).max())
    out=[]
    for (rule,m),g in t.groupby(['distance_rule','mult']):
        assert len(g)==12 and g.groupby('experiment').size().eq(3).all()
        scenario=g.groupby('experiment')[['gain_raw','gain_anchored']].mean()
        item=dict(distance_rule=rule,mult=m,year=2090,static_raw_twh=g.R.mean(),
                  expanded_raw_twh=g.L3.mean(),gain_raw_twh=scenario.gain_raw.mean(),
                  static_anchored_twh=(g.R*g.factor).mean(),gain_anchored_twh=scenario.gain_anchored.mean())
        for s,r in scenario.iterrows():
            item[s+'_raw_twh']=r.gain_raw
            item[s+'_anchored_twh']=r.gain_anchored
        out.append(item)
    print(pd.DataFrame(out).iloc[:,:8].to_string(index=False),flush=True)
    return out

def bias():
    pairs=pd.read_csv(llm/'audit_pairs.csv')
    assert pairs.entity_id.nunique()==471 and not pairs.duplicated(['entity_id','field']).any()
    out=[]
    for src,key in [('ecology','ecological'),('engineering','maintenance'),('country','national'),('province','provincial')]:
        sample=pairs[pairs.dimension==src]
        p=sample.dropna(subset=['codex_score','claude_score'])
        diff=p.codex_score-p.claude_score
        match(diff,-p.claude_minus_codex,1e-14)
        u=p.groupby('entity_id')[['codex_score','claude_score']].mean()
        match(diff.mean(),(u.codex_score-u.claude_score).mean(),1e-14)
        row=dict(dimension=key,sampled_entities=sample.entity_id.nunique(),valid_entities=len(u),valid_pairs=len(p),
                 primary_mean=u.codex_score.mean(),secondary_mean=u.claude_score.mean(),mean_bias=diff.mean())
        if key=='national':
            assert p.groupby('entity_id').size().eq(2).all()
            for k,value in diff.groupby(p.field).mean().items():row[k+'_bias']=value
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False),flush=True)
    return out

def compare(inv,terms,checks):
    matrix=pd.read_csv(aggregate/'matrix_2x2_comparison.csv').query('hydro and (cell=="A" or (cell=="D" and road=="all"))').set_index(['cell','endpoint'])
    roads=inv.road_vec_all_km
    lines=inv['2026_gmwid_line']
    towns=inv.landscan
    variants=[('reference',.02,None,900),('OM1',.01,None,900),('OM3',.03,None,900)]
    variants+=[('WACC'+str(w),.02,w/100,900) for w in [4,8,12]]
    variants+=[('CAPEX'+str(c),.02,None,c) for c in [600,1200,1500]]
    out=[]; unlock=[]; errors=[]
    nodes,weights=leggauss(4)
    for e,t,v in terms:
        r=inv.loc[t.index]
        l2=v['l2']/1000
        unit=l2*v['tech']*v['ok']*v['w']
        pop=towns.loc[t.index].to_numpy(float)
        p=pop<=10+LANDSCAN_ALLOWANCE_KM
        p20=pop<=20+LANDSCAN_ALLOWANCE_KM
        assert np.array_equal(p,v['pop'])
        for cell in ('A','D'):
            if cell=='A':
                rd=r['grip_road_distance_'+('upper' if e=='lower' else 'lower')+'_bound_km_v115'].to_numpy(float)
                grid=v['grid']
                assert np.array_equal(rd<=10,v['road'])
            else:
                rd=roads.loc[t.index].to_numpy(float)
                gd=np.maximum(0,lines.loc[t.index].to_numpy(float)-(0 if e=='lower' else MAX_GRID_SAMPLE_SPACING_KM/2))
                grid=(gd<=25)|r.grand_hydropower_evidence.fillna(False).to_numpy(bool)
            road=rd<=10
            road20=rd<=20
            ref=matrix.loc[(cell,e)]
            base=unit[road&grid&p].sum()
            one_r=unit[road20&~road&grid&p].sum()
            one_p=unit[p20&~p&grid&road].sum()
            both=unit[road20&grid&p20].sum()-base
            overlap=unit[road20&~road&p20&~p&grid].sum()
            pop_only=unit[road&grid&~p].sum()
            far_p=unit[road&grid&~p20].sum()
            match([base,both,one_r+one_p+overlap,pop_only,unit[road20&grid&p].sum()-base,unit[road&grid&p20].sum()-base],
                  [ref.l3,ref.unlock20,both,one_p+far_p,one_r,one_p])
            unlock.append(dict(cell=cell,endpoint=e,l3_twh=base,road_only_20_twh=one_r,pop_only_20_twh=one_p,
                          joint_20_twh=both,both_required_20_twh=overlap,pop_sole_locked_twh=pop_only,
                          pop_sole_beyond20_twh=far_p,pop_shapley3_twh=ref.phi3_pop))
        assert cell=='D'
        dev=t.development_area_fraction.to_numpy()
        uptime=1-t.wind_downtime_share.to_numpy(float)
        footprint=np.minimum(r.area_km2.to_numpy()*np.where(r.wb_type.eq('reservoir'),.3,.1),30.)
        y=t.L1_gwh.to_numpy()*10/footprint*uptime
        factor=t.maintenance_cost_factor.to_numpy()
        rates=econ.loc[r.country_iso3_v117.to_numpy(),'wacc'].to_numpy()
        valid=l2>0
        for name,om,wacc,cap in variants:
            o,en=annuity_sums(rates if wacc is None else wacc)
            cost=1000*cap*(1+om*factor*o)/(y*en)
            if name=='reference':
                match(cost,t.adjusted_cost_usd_mwh,1e-9)
                checks['cost_max_abs_'+e]=float(abs(cost-t.adjusted_cost_usd_mwh).max())
            ok=cost<=CUTOFF
            site_l3=l2*v["tech"]*ok*dev*uptime*road*grid*p
            l3=site_l3.sum()
            reservoir_share_pct=100*site_l3[r.wb_type.eq("reservoir").to_numpy()].sum()/l3
            if name=="reference": match(reservoir_share_pct,ref.reservoir_pct)
            s=shp(l2,t,[road,grid,p],ok,dev,l3)
            # An independent integral evaluation of all eight Shapley losses.
            X=np.column_stack([t.depth_pass,t.wind_structural_pass,road,grid,p,ok,dev,uptime])[valid].astype(float)
            match(l3,np.sum(l2[valid]*X.prod(axis=1)))
            phi=np.zeros(8)
            for node,wt in zip((nodes+1)/2,weights/2):
                q=1-node*(1-X)
                phi+=wt*((l2[valid]*q.prod(axis=1))[:,None]*(1-X)/q).sum(axis=0)
            vals=np.array([s['phi8_'+k] for k in ['depth','wind_structural','road','grid','population','cost','development_area','wind_downtime']])
            match(phi,vals)
            errors.append(float(abs(phi-vals).max()))
            if name=='reference':
                match(l3,ref.l3)
                for k,z in s.items():match(z,ref[k])
            out.append(dict(cell='D',endpoint=e,variant=name,om_pct=om*100,wacc_pct='national' if wacc is None else wacc*100,
                            capex_usd_kw=cap,l3_twh=l3,reservoir_share_pct=reservoir_share_pct,**s))
    checks['max_abs_error_8factor_twh']=max(errors)
    print(pd.DataFrame(out)[['endpoint','variant','l3_twh','access_loss','cost_loss','access_cost','road_grid_cost']].to_string(index=False),flush=True)
    print(pd.DataFrame(unlock).to_string(index=False),flush=True)
    return out,unlock


def verify(data,archive):
    records=[]
    for section in ['d_economic','unlock20','llm_bias','fig5']:
        assert len(data[section])==len(archive[section])
        for current,ref in zip(data[section],archive[section]):
            assert set(ref)==set(current)
            for field,value in ref.items():
                if isinstance(value,str):
                    assert value==current[field],(section,field)
                else:
                    match(value,current[field])
            records.append(dict(section=section,**current))
    assert len(records)==41
    return pd.DataFrame(records)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs',type=Path)
    parser.add_argument('--road-table',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    archive=json.loads((aggregate/(stem+'.json')).read_text())
    flat=pd.read_csv(aggregate/(stem+'.csv'),float_precision='round_trip')
    reference=verify(archive,archive)
    reference["wacc_pct"]=reference["wacc_pct"].astype("string")
    flat["wacc_pct"]=flat["wacc_pct"].astype("string")
    pd.testing.assert_frame_equal(reference,flat[reference.columns],check_dtype=False,atol=1e-9,rtol=0)
    if not any([args.outputs,args.road_table,args.out]):
        verify({**archive,'llm_bias':bias()},archive)
        print('PASS 41 archived records aligned, paired-score bias recalculated. Supply staged inputs for site recomputation.')
        return
    if not all([args.outputs,args.road_table,args.out]):
        parser.error('Recomputation requires --outputs, --road-table, --out together')
    if args.out.resolve()==aggregate.resolve():
        parser.error('Choose a separate output directory')
    inv=inputs(args.outputs)
    checks={}
    economics,unlock=compare(inv,baseline(args.outputs,inv),checks)
    data=dict(d_economic=economics,unlock20=unlock,llm_bias=bias(),
              fig5=future(inv,checks,args.outputs,args.road_table),checks=checks,metadata=archive['metadata'])
    frame=verify(data,archive)
    args.out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.out/(stem+'.csv'),index=False)
    (args.out/(stem+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False,default=float)+'\n')
    print('PASS 41 recomputed records matched the release',checks)

if __name__=='__main__':
    main()
