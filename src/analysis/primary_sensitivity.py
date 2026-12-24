"""Recompute weight, financing, threshold and cross-model agreement tables from the prepared inventory archive."""
from pathlib import Path
import argparse

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    import pandas as pd
    import numpy as np
    from scipy.stats import spearmanr
    from src.pipeline.connection_cost_20km_repro_20261224 import inputs,partition,distances
    from src.core.fpv_hierarchy_kernel import compute_lcoe_usd_mwh,compute_shapley_losses
    root=Path(__file__).resolve().parents[2]
    O=opt.inputs
    OUT=opt.out
    src=root/'data/llm_scores'
    read=pd.read_csv
    def save(path,rows):
        pd.DataFrame(rows).to_csv(path,index=False)
    def check(a,b):
        np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)
    inv=inputs(O)
    iso=inv.country_iso3_v117
    idx,countries=pd.factorize(iso,sort=True)
    def by(v):
        return np.bincount(idx,weights=v,minlength=len(countries))
    area=np.minimum(inv.area_km2.to_numpy()*np.where(inv.wb_type.eq('reservoir'),.3,.1),30.)
    wa=read(root/'data/aggregates/country_cost_trajectories_wacc_learning.csv').query("scenario=='present' and year==2020").set_index('ISO3').loc[iso,'wacc'].to_numpy()
    def terms(t):
        l2=t.L2_gwh.to_numpy(float)/1000
        tech=t.depth_pass.to_numpy(bool)&t.wind_structural_pass.to_numpy(bool)
        dev=t.development_area_fraction.to_numpy(float)
        up=1-t.wind_downtime_share.to_numpy(float)
        ok=t.adjusted_cost_usd_mwh.to_numpy(float)<=100
        return l2,tech,dev,up,ok,l2*tech*dev*up*ok
    def country_cost(y,m,cap,w):
        return compute_lcoe_usd_mwh(y,w,capex_usd_kwp=cap,maintenance_multiplier=m)
    def shp(l2,t,x,ok,d,total):
        take=l2>0
        names=['depth','wind_structural','road','grid','population','cost','development_area','wind_downtime']
        vals=[t.depth_pass,t.wind_structural_pass,*x,ok,d,1-t.wind_downtime_share]
        phi=compute_shapley_losses(l2[take],{'phi8_'+k:np.asarray(v,dtype=float)[take] for k,v in zip(names,vals)})
        check(sum(phi.values()),l2.sum()-total)
        rg=phi['phi8_road']+phi['phi8_grid']
        access=rg+phi['phi8_population']
        cost=phi['phi8_cost']
        return dict(**phi,access_loss=access,road_grid_loss=rg,cost_loss=cost,access_cost=access/cost,road_grid_cost=rg/cost)
    pairs=read(src/'audit_pairs.csv')
    assert pairs.entity_id.nunique()==471 and len(pairs)==489
    def reliability(label,a):
        vals=a[['codex_score','claude_score']].dropna().to_numpy()
        n,k=vals.shape
        row=vals.mean(1,keepdims=True);col=vals.mean(0,keepdims=True)
        msr=k*row.var(ddof=1);msc=n*col.var(ddof=1)
        mse=np.square(vals-row-col+vals.mean()).sum()/((n-1)*(k-1))
        icc=(msr-mse)/(msr+(k-1)*mse+k*(msc-mse)/n)
        alpha=1-np.mean(np.square(vals[:,0]-vals[:,1]))/(2*vals.var(ddof=1))
        return dict(dimension=label,entities=a.entity_id.nunique(),score_rows=len(a),valid_pairs=n,valid_entities=a.dropna(subset=['codex_score','claude_score']).entity_id.nunique(),ICC_A1=icc,krippendorff_alpha_interval=alpha,primary_minus_secondary=(vals[:,0]-vals[:,1]).mean())
    nat=pairs.query("dimension=='country'")
    save(OUT/'cross_model_icc_v2.csv',[reliability(label,pairs.query('dimension==@key')) for label,key in zip(['ecological','maintenance','national','provincial'],['ecology','engineering','country','province'])])
    save(OUT/'national_icc_detail.csv',[reliability(k,a) for k,a in nat.groupby('field')]+[reliability('two_field_mean',nat.groupby('entity_id',as_index=False)[['codex_score','claude_score']].mean())])
    sc=pd.read_parquet(src/'waterbody_scores.parquet').set_index('wb_id').loc[inv.index]
    fields=['ecological_suitability','maintenance_ease','renewable_support','finance_delivery','implementation_offset']
    res=inv.wb_type.eq('reservoir').to_numpy()
    out=[[],[],[]]
    for end in ['lower','upper']:
        t=partition(O,inv,end)
        l2,tech,dev,up,ok,unit=terms(t)
        l1=t.L1_gwh.to_numpy()/1000
        r,g,p=distances(inv,'II',end)
        x=[r<=10,g<=25,p<=10.95]
        access=np.logical_and.reduce(x)
        y=l1*10000/area*up
        base=unit*access
        b=by(base); top=np.argsort(-b)[:10]
        def run(alpha=.5,conservative=True,use_fin=True,cap=100):
            defaults=[0,0,0,0,-.15] if conservative else [1,1,1,1,0]
            e,m,n,f,o=sc[fields].fillna(dict(zip(fields,defaults))).to_numpy(float).T
            d=1-alpha*(1-np.clip(((n+f)/2 if use_fin else n)+o,0,1))
            cost=country_cost(y,1+alpha*(1-m),900,wa)
            l2a=l1*t.env_pass.to_numpy()*(1-alpha*(1-e))
            a=l2a*tech*(cost<=cap)*d*up
            val=a*access
            if alpha==.5 and conservative and use_fin and cap==100:
                check(a,unit);check(l2a,l2)
            s=shp(l2a,t,x,cost<=cap,d,val.sum())
            c=by(val); top2=np.argsort(-c)[:10]
            return dict(endpoint=end,alpha=alpha,missing='conservative' if conservative else 'penalty-free',finance_score=use_fin,threshold_usd_mwh=cap,L2_twh=l2a.sum(),L25_twh=a.sum(),L3_twh=val.sum(),delta_L3_twh=val.sum()-base.sum(),delta_L3_pct=100*(val.sum()/base.sum()-1),reservoir_share_pct=100*val[res].sum()/val.sum(),locked_pct_L25=100*(1-val.sum()/a.sum()),spearman_ref_top10=spearmanr(b[top],c[top]).statistic,top10_overlap=len(set(top)&set(top2)),top10_iso3=' '.join(countries[top2]),**s)
        out[0].extend(run(alpha=v) for v in [0,.25,.5,.75])
        out[1].extend(run(conservative=u,use_fin=v) for u in (True,False) for v in (True,False))
        out[2].extend(run(cap=v) for v in [75,100,125])
    for filename,rows in zip(['llm_alpha','llm_penalty_and_fin','lcoe_threshold'],out):
        save(OUT/(filename+'_v2.csv'),rows)


if __name__=="__main__":
    main()
