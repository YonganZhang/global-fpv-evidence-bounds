"""Numerical cells exported from the accompanying notebook. Offline inputs only."""

def run(root):
    import io, hashlib, zipfile
    from pathlib import Path
    from math import comb
    import numpy as np
    import pandas as pd
    from scipy.stats import fisher_exact
    checks = set()
    def verify(label, flag):
        checks.discard(label)
        if not bool(flag):
            raise AssertionError(label)
        checks.add(label)
    def close(label, a, b, tol=1e-6):
        checks.discard(label)
        np.testing.assert_allclose(a,b,atol=tol,rtol=0,err_msg=label)
        checks.add(label)
    def show(label, table):
        pass
    def digest(b):
        return hashlib.sha256(b).hexdigest()
    ZIP_HASH = '7fd441f8e96c9ba3909da217fb49eff8dc25488a3ff26ed02df4878072f2a680'
    MANIFEST_HASH = '628e582f25e55512b3d4c4b615915a9e3d1b8389e32e9507f27843dbff1c8bb2'

    content=(root/'repro_bundle.zip').read_bytes()
    verify('Pinned ZIP digest',digest(content)==ZIP_HASH)
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        files={n:z.read(n) for n in z.namelist()}
    folder={f.name:f.read_bytes() for f in (root/'repro_bundle').iterdir() if f.is_file() and not f.name.startswith('.')}
    if files!=folder:
        raise AssertionError('Folder and archive differ')
    origin='verified local ZIP and directory'
    manifest=files.pop('SHA256SUMS.txt')
    verify('Pinned manifest',digest(manifest)==MANIFEST_HASH)
    pairs=[line.split('  ',1) for line in manifest.decode().splitlines()]
    verify('File set',set(files)=={n for h,n in pairs})
    for h,n in pairs:
        verify(n,digest(files[n])==h)
    def load(name):
        return pd.read_csv(io.BytesIO(files[name+'.csv']))
    print(f'Verified {len(files)} data files from {origin}.')
    host=load('host_energy')
    levels=['L1','L2','L25','L3']
    tot=host.groupby('endpoint')[levels].sum()
    lo=tot.loc['lower']
    verify('199,976 hosts at each endpoint',host.groupby('endpoint').n.sum().eq(199976).all())
    verify('Nested levels',(np.diff(host[levels].values,axis=1)<=1e-8).all())
    close('Lower totals',lo,[16735.026386,3985.604501,2586.888415,1441.696695],2e-6)
    close('Upper totals',tot.loc['upper'],[16735.026386,4561.281569,3020.572626,1777.865952],2e-6)
    ep=load('current_endpoints')
    for lv in ['L2','L3']:
        q=ep[ep.level==lv].set_index('profile')
        close(lv+' endpoint cross-check',q.loc['Core',['lower_twh','upper_twh']].astype(float),tot[lv])
        close(lv+' shares',q[['lower_twh','upper_twh']].to_numpy()*100/lo.L1,q[['lower_pct','upper_pct']].values)
    close('Full assumption bounds',ep.query("profile=='Conservative'").lower_twh,[2838.139,1014.917],.00051)
    h=host[host.endpoint=='lower'].set_index('host').copy()
    h['retention_pct']=100*h.L3/h.L1
    ratio=h.at['reservoir','retention_pct']/h.at['lake','retention_pct']
    close('Host retention ratio',ratio,5,.04)
    res=host[host.host=='reservoir'].set_index('endpoint').L3/tot.L3*100
    close('Reservoir shares',res,[70.066,75.374],.001)
    sensitivity=load('sensitivity_key').set_index(['case','endpoint']).sort_index()
    sensitivity['total_twh']=sensitivity.reservoir_twh+sensitivity.lake_twh
    sensitivity['reservoir_pct']=100*sensitivity.reservoir_twh/sensitivity.total_twh
    close('Uniform 10% reservoir share',sensitivity.loc['uniform_10pct','reservoir_pct'].to_numpy(),[53.79255,59.12070],.00001)
    close('No hydropower credit reservoir share',sensitivity.loc['no_hydropower_credit','reservoir_pct'].to_numpy(),[69.73839,75.26449],.00001)
    close('No hydropower credit L3',sensitivity.loc['no_hydropower_credit','total_twh'].to_numpy(),[1426.0864,1769.9755],.0001)
    show('ED Table 2 · coverage and hydropower sensitivity',sensitivity.reset_index())
    show('Core totals',tot)
    show('Host-specific retention',h)
    print(f'Retention ratio {ratio:.3f}×. Absolute output ratio {h.at["reservoir","L3"]/h.at["lake","L3"]:.3f}×.')

    co=load('coalitions')
    names=load('factor_names')
    ref=load('shapley_check').set_index('constraint')
    attribution=[]
    for stage,start,end,n in [('L1_to_L2',lo.L1,lo.L2,6),('L2_to_L3',lo.L2,lo.L3,8)]:
        v=co[co.stage==stage].set_index('mask').remaining_twh.sort_index()
        verify(stage+' all coalitions',list(v.index)==list(range(1<<n)))
        close(stage+' energy boundaries',[v[0],v.iloc[-1]],[start,end])
        phi={}
        for row in names[names.stage==stage].itertuples():
            bit=1<<row.bit
            value=sum((v[m]-v[m|bit])/(n*comb(n-1,bin(m).count('1'))) for m in range(1<<n) if not (m&bit))
            phi[row.factor]=value
            close(row.factor,value,ref.at[row.factor,'shapley_TWh'])
            attribution.append([stage,row.factor,value,100*value/start])
        verify(stage+' factor count',len(phi)==n)
        close(stage+' loss conservation',sum(phi.values()),start-end)
    access=sum(phi[k] for k in ['road','grid','population'])
    close('Access to cost ratio',access/phi['cost'],5.44,.005)
    show('Marginal losses',pd.DataFrame(attribution,columns=['stage','constraint','TWh','stage_pct']))

    masks=load('access_masks')
    pricing=load('twenty_km_pricing').set_index('endpoint')
    results=[]
    for end,t in tot.iterrows():
        v=masks[masks.endpoint==end].pivot(index='failed_mask',columns='km',values='twh')
        close(end+' access pools',v.sum(),[t.L25,t.L25])
        close(end+' current access',v.at[0,10],t.L3)
        losses=[sum(v.at[m,10]/bin(m).count('1') for m in range(1,8) if m&bit) for bit in (1,2,4)]
        gap=t.L25-t.L3
        gain=v.at[0,20]-t.L3
        close(end+' allocates gap',sum(losses),gap)
        close(end+' near-term gain',gain,pricing.at[end,'eligible_twh'])
        results.append([end,gap,*losses,gain,100*gain/gap,100*pricing.at[end,'passing_twh']/gain])
    a=pd.DataFrame(results,columns=['endpoint','locked','road','grid','population','gain20','locked_pct_released','priced_pct'])
    close('Locked potential',a.locked,[1145.192,1242.707],.001)
    close('Joint release',a.gain20,[297.290,352.480],.001)
    close('Near-term pricing',a.priced_pct,[91.248,92.520],.001)
    show('Access losses and joint expansion',a)
    full=load('full_distance_pricing').set_index('endpoint').reindex(tot.index)
    full['passing_twh']=full.passing_near_twh+full.passing_other_twh
    full['near_pct']=100*full.passing_near_twh/full.passing_twh
    close('Full-distance pool',full.passing_twh+full.over_budget_twh,tot.L25)
    close('Full-distance passing energy',full.passing_twh,[2309.85859,2748.21005],.00001)
    close('Full-distance near share',full.near_pct,[83.92770,86.29721],.00001)
    show('ED Table 2 · full-distance pricing in the 2020s',full)

    traj=load('transmission')
    verify('Physical runs',len(traj)==85 and not traj.duplicated(['model','experiment','year']).any())
    traj['feeders']=traj.static+traj.feeder_available*((traj.year-2020)/70)
    tiers=['static','feeders','km20','km50','km100']
    for k in (20,50,100):
        traj['km'+str(k)]=traj.feeders+traj['extra_'+str(k)]
    verify('Tier nesting',(np.diff(traj[tiers+['L25']].values,axis=1)>=-1e-7).all())
    late=traj[traj.year==2090].copy()
    close('Reference anchor',traj.loc[traj.year==2020,tiers].values,lo.L3)
    close('2090 endpoints',late[tiers].mean().values[[0,1,3,4]],[1669.061,1929.715,2717.756,3018.345],.00051)
    strict=(late.km100-late.static+late.static_strict).mean()
    close('Strict total',strict,3015.457,.00051)
    pct=100*late[tiers].div(late.L25,axis=0).groupby(late.experiment).mean()
    close('2090 shares',pct.km100,[87.19,82.07,75.82,73.45],.006)
    show('2090 output in TWh per year',late.groupby('experiment')[tiers+['L25']].mean())
    show('2090 share of cost-viable output in percent',pct)
    show('Progressive output across all windows',traj.groupby(['year','experiment'])[tiers].mean())

    bins=load('remote_bins')
    verify('Explicit tail',len(bins)==12*25 and np.isinf(bins.upper).sum()==12)
    v=bins.pivot(index=['model','experiment'],columns='lower',values='remote_twh')
    p=late.set_index(['model','experiment']).loc[v.index]
    for k in [20,50,100]:
        close('Remote bins through '+str(k),v.loc[:,v.columns<k].sum(axis=1),p['extra_'+str(k)])
    byssp=v.groupby(level='experiment').mean()
    feed=p.feeder_available.groupby(level='experiment').mean()
    all_remote=byssp.sum(axis=1)
    increments=byssp.drop(columns=250).copy()
    increments.insert(0,0,feed)
    capture=increments.cumsum(axis=1).div(all_remote+feed,axis=0)*100
    curve=pd.DataFrame({'radius_km':np.arange(0,251,10),'interval_twh':np.r_[0,increments.mean()],'capture_pct':np.r_[0,capture.mean()]})
    curve['twh_per_km']=curve.interval_twh/10
    curve.loc[[0,1],'twh_per_km']=np.nan
    verify('No continuous slope for static or feeder cases',curve.twh_per_km.isna().equals(curve.radius_km.le(10)))
    # The open tail contributes to the denominator only. Exclude the discrete feeders.
    remote=v.sum(axis=0).sort_index()
    finite=remote.drop(index=250)
    edges=np.r_[10.95,finite.index.to_numpy()+10]
    cum_energy=np.r_[0,finite.cumsum().to_numpy()]
    verify('Remote 80% target bracketed',cum_energy[-1]>=.8*remote.sum())
    d80=np.interp(.8*remote.sum(),cum_energy,edges)
    close('Remote-only 80% radius in km',d80,91.16,.005)
    print(f'Pooled remote-only 80% radius, interpolated from bins: {d80:.2f} km')
    close('100 km with feeders',curve.loc[10,'capture_pct'],86.0051,.0002)
    close('Remote-only pooled percent',100*p.extra_100.sum()/v.values.sum(),82.96,.01)
    close('Selected interval slopes',curve.loc[[2,5,10,11,15],'twh_per_km'],[30.47,11.18,4.38,2.66,2.11],.006)
    show('Reach audit by interval ending radius',curve)
    s=load('delivery_108')
    verify('108 unique combinations',len(s)==108 and not s.duplicated(['cap','tx_musd_km','wacc','om','span']).any())
    close('Strict accounting',s.delivery_100-s.strict_100,s.baseline_over_budget)
    s['capture_pct']=100*s.remote_100/s.remote_allin
    close('Full sensitivity range',[s.capture_pct.min(),s.capture_pct.max()],[81.10,85.38],.005)
    base=s.query("tx_musd_km==0.3 and span=='max' and om=='crf' and wacc=='fixed8'").set_index('cap')
    close('Tight cap',base.loc[75,['delivery_100','remote_100']].astype(float),[2937.959,1012.777],.0006)
    show('Cost ceilings with reference connection assumptions',base[['delivery_100','strict_100','remote_100','capture_pct']])
    pop=load('population').set_index('experiment')
    close('Population sensitivity',pop.loc['all',['delta_anc_400','delta_anc_800']],[10.761,-14.621],.0006)
    for density in (400,800):
        delta=pop[f'delta_anc_{density}']
        close(f'Population change at {density}',pop[f'future_anc_{density}']-pop[f'frozen_anc_{density}'],delta)
        close(f'Population entries and exits at {density}',pop[f'entries_anc_{density}']-pop[f'exits_anc_{density}'],delta)
        close(f'Population pathway mean at {density}',delta.drop('all').mean(),delta.at['all'])
    close('SSP3-7.0 population effect at 400',pop.at['ssp370','delta_anc_400'],-14.691,.0005)
    show('Population transition sensitivity',pop[['delta_anc_400','delta_anc_800']])

    countries=load('fig4_all_country_benefits')
    # Use all 179 countries including zero-output countries, before matching demand.
    def national_gini(energy):
        y=np.sort(np.asarray(energy,dtype=float))
        n=len(y)
        return (2*np.arange(1,n+1)-n-1)@y/(n*y.sum())
    national=countries[countries.endpoint=='lower'].set_index('ISO').L3_generation_twh
    gain500=load('country_access_500km').set_index('ISO').additional_twh.reindex(national.index)
    verify('National 500 km coverage',len(national)==179 and gain500.notna().all() and gain500.ge(0).all())
    g0=national_gini(national)
    g500=national_gini(national+gain500)
    close('National L3 Gini',g0,.8957,.00005)
    close('National 500 km Gini',g500,.89695,.000005)
    shares=100*national/national.sum()
    trio=shares.loc[['USA','CHN','IND']].sum()
    close('US China India share of global L3',trio,56.5,.05)
    close('Canada share of global L3',shares.at['CAN'],2.2,.05)
    print(f'National Gini: {g0:.4f} at reference conditions, {g500:.4f} at 500 km')
    print(f"Global L3 shares: US, China and India {trio:.1f}% combined, Canada {shares.at['CAN']:.1f}%")
    w=[]
    matched_total_twh=25090.0
    for end,q in countries.groupby('endpoint'):
        matched=q.L3_demand_ratio_pct.notna()
        verify(end+' country counts',len(q)==179 and q.ISO.nunique()==179 and matched.sum()==142
               and all(q[k+'_demand_ratio_pct'].notna().equals(matched) for k in ['L1','L2']))
        for level in ['L1','L2','L3']:
            energy=q[level+'_generation_twh']
            ratios=q.loc[matched,level+'_demand_ratio_pct']
            close(end+level+' inventory closure',energy.sum(),tot.loc[end,level])
            share=100*energy[matched].sum()/matched_total_twh
            if level=='L3':
                close(end+' matched L3 generation and global share',
                      [energy[matched].sum(),round(share,1)],
                      {'lower':[1430.247,5.7],'upper':[1764.627,7.0]}[end],.00051)
            w.append([end,level,q[level+'_water_saving_km3'].sum(),100*q[level+'_evap_known_generation_twh'].sum()/energy.sum(),share,*[int((ratios>=k).sum()) for k in [10,50,100]]])
    water=pd.DataFrame(w,columns=['endpoint','level','km3_per_year','known_pct','demand_pct','ge10','ge50','ge100'])
    l3=water[water.level=='L3']
    close('Avoided evaporation',l3.km3_per_year,[26.393,32.849],.00051)
    close('Demand thresholds',l3[['ge10','ge50','ge100']],[[44,11,5],[52,12,5]])
    close('Known L3 generation share',l3.known_pct,[98.6,98.8],.05)
    show('Generation and water coverage',water)

    hosts=load('operating_hosts')
    bg=load('background')
    expected=load('case_check').set_index(['endpoint','pool','metric'])
    tests=[]
    verify('18 distinct hosts',hosts.wb_id.nunique()==18 and len(hosts)==36 and not hosts.duplicated(['endpoint','wb_id']).any())
    for _,row in bg.iterrows():
        e,group=row.endpoint,row.pool
        sample=hosts[hosts.endpoint==e]
        if group=='L2':
            sample=sample[sample.L2]
        n=len(sample)
        for metric in ['reservoir','road10','grid25','road20_grid25','pop10','L3']:
            k=int(sample[metric].sum())
            b,N=int(row[metric]),int(row.n)
            p=fisher_exact([[k,n-k],[b,N-b]],alternative='two-sided')[1]
            answer=expected.loc[e,group,metric]
            close(e+group+metric+' counts',[k,n,b,N],answer[['k','n','other_k','other_n']].astype(int))
            verify(e+group+metric+' Fisher',np.isclose(p,answer.two_sided_p,atol=1e-25,rtol=1e-7))
            tests.append([e,group,metric,k,n,b,N,f'{p:.4g}'])
    verify('All tests computed',len(tests)==24)
    show('Disjoint background and sample',pd.DataFrame(tests,columns=['endpoint','pool','metric','k','n','others_k','others_n','two_sided_p']))
    print(f'PASS | {len(checks)} checks | 320 coalitions | 85 physical runs | 108 delivery settings | 24 Fisher tests')
    return sorted(checks)
