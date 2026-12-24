"""Recompute S11h from site_index.csv, sites/ and trajectories_models.csv in the delivery archive."""
from pathlib import Path
import argparse

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    import pandas as pd,numpy as np
    from itertools import product
    B=opt.out
    D=opt.inputs
    idx=pd.read_csv(D/'site_index.csv').query('year==2090')
    assert len(idx)==12 and idx.groupby('experiment').size().eq(3).all()
    x=pd.concat([pd.read_parquet(D/'sites'/a.filename,columns='pop road grid local reservoir installed_mw annual_mwh plant anchored_twh'.split()).assign(ssp=a.experiment,model=a.model) for a in idx.itertuples()],ignore_index=True)
    ref=pd.read_csv(D/'trajectories_models.csv').query('year==2090').set_index(['model','experiment'])
    scenarios=[('reference',False,0,0,1),('tier_only',True,0,0,1),('tier_station',True,.115,0,1),('tier_loss',True,0,.0075,1),('tier_detour',True,0,0,1.25)]
    scenarios.extend((f'joint_{i:02d}',True,*s) for i,s in enumerate(product([.08,.115,.15],[.005,.0075,.01],[1.2,1.25,1.3]),1))
    def calculate(t,n,ssp,model='mean'):
        p,r,g,local,res,mw,annual,plant,w=[t[k].to_numpy() for k in 'pop road grid local reservoir installed_mw annual_mwh plant anchored_twh'.split()]
        w=w/n
        assert np.all(mw>0) and np.all(annual>0) and not np.any(local&(p>10.95))
        span=np.maximum(g,p)
        order=np.argsort(p);order2=np.argsort(span)
        rate=np.select([mw<50,mw<=300],[.25,.45],default=.80)
        crf=.08/(1-1.08**(-25))
        static=w[local].sum()
        staticres=w[local&res].sum()
        def d80(x,o,a):
            c=np.cumsum(a[o])
            return x[o[np.searchsorted(c,.8*c[-1])]]
        for name,tier,fee,loss,detour in scenarios:
            line=span*detour
            eff=np.maximum(0,1-loss*line/100)
            dollars=plant+1e6*crf*(.5*r+line*(rate if tier else .3)+fee*mw)/annual
            ok=(eff>0)&(dollars<=100*eff)
            v=w*eff*ok
            add=np.where(local,0,v)
            remote=np.where(p>10.95,add,0)
            feed=add.sum()-remote.sum()
            total=static+add.sum()
            z=dict(scenario=name,experiment=ssp,model=model,runs=n,capacity_tiered=tier,station_Musd_per_MW=fee,loss_pct_per_100km=loss*100,detour=detour,static_twh=static,feeder_twh=feed,remote_unlimited_twh=remote.sum(),total_unlimited_twh=total,D80_km=d80(p,order,remote),D80_line_km=d80(line,order2,remote),static_reservoir_pct=100*staticres/static)
            for k in (50,100):
                inside=p<=k
                new=add[inside].sum()
                rem=remote[inside].sum()
                z.update({f'remote_{k}_twh':rem,f'gain_{k}_twh':new,f'total_{k}_twh':static+new,f'strict_{k}_twh':v[inside].sum(),f'capture_{k}_pct':100*rem/remote.sum(),f'capture_with_feeder_{k}_pct':100*new/add.sum(),f'line_capture_{k}_pct':100*remote[line<=k].sum()/remote.sum(),f'reservoir_{k}_pct':100*(staticres+add[inside&res].sum())/(static+new),f'remote_reservoir_{k}_pct':100*remote[inside&res].sum()/rem})
            assert static<=z['total_50_twh']<=z['total_100_twh']<=total<=w.sum()+1e-7
            if name=='reference' and n==1:
                row=ref.loc[model,ssp]
                np.testing.assert_allclose([static,static+feed,total,z['total_50_twh'],z['total_100_twh'],z['strict_100_twh']],row[['static_local_L3','local_feeder_sat_allin100','delivery_unbounded_allin100','delivery_50km_allin100','delivery_100km_allin100','strict_100km_allin100']].to_numpy(float),atol=1e-7,rtol=0)
            yield z
    models=pd.DataFrame([z for (ssp,model),t in x.groupby(['ssp','model']) for z in calculate(t,1,ssp,model)])
    ssps=pd.DataFrame([z for ssp,t in x.groupby('ssp') for z in calculate(t,3,ssp)])
    out=pd.DataFrame(calculate(x,12,'pooled'))
    for col in ['capture_100_pct','capture_with_feeder_100_pct','line_capture_100_pct','D80_km']:
        for func in ['mean','min','max']:
            out['ssp_'+func+'_'+col]=out.scenario.map(ssps.groupby('scenario')[col].agg(func))
    for col in ['static_twh','remote_100_twh','total_100_twh','total_unlimited_twh']:
        np.testing.assert_allclose(out[col],out.scenario.map(models.groupby('scenario')[col].mean()),atol=1e-7,rtol=0)
    for suffix,frame in [('',out),('_ssp',ssps),('_models',models)]:
        frame.to_csv(B/('S11h_capacity_tiered_delivery'+suffix+'.csv'),index=False)
    print(out.iloc[[0,1,5,18,-1]][['scenario','total_100_twh','D80_km','D80_line_km','capture_100_pct','line_capture_100_pct','reservoir_100_pct']].to_string(index=False))


if __name__=="__main__":
    main()
