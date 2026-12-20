"""Run in this directory with ../../.venv-fpv/bin/python -B cross_sensitivity_d_economic.py."""
from analyze import (D,G,P,fw,baseline,np,pd,json,annuity_sums,econ,shp,CUTOFF,
                     popfile,llm,aggregate,MAX_GRID_SAMPLE_SPACING_KM)
from src.analysis import infrastructure_growth_20261104 as ig
from numpy.polynomial.legendre import leggauss
from unittest.mock import patch

stem='cross_sensitivity_d_economic'
def match(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)

def future(inv,checks):
    rates=ig.road_rates()
    paces={'bau':1.,'x2':2.,'x2.5':2.5,'x3':3.,'x10':10.}
    variants=[(k,'full','continue') for k in ('expected','conservative','bound')]
    rows=[]
    with patch.object(ig,'RATES',paces),patch.object(ig,'VARIANTS',variants):
        for name in fw.SETS:
            roots=fw.roots(name)
            gate=pd.read_parquet(roots['gate'],columns=['wb_id','ssp','year','future_pass_delta_method'])
            for path in sorted((roots['constraints']/'waterbody_partitions').glob('*__ssp*__2081_2100__central.parquet')):
                key=tuple(path.stem.split('__'))
                runs=ig.rows_for(key,path,inv,gate,inv[fw.DIST_COLUMNS],None,rates)
                rows.extend(r for r in runs if r['rate']!='frozen')
    t=pd.DataFrame(rows)
    t['mult']=t.rate.map(paces)
    assert len(t)==180 and not t.duplicated(['experiment','model','mult','distance_rule']).any()
    assert set(t.experiment)==set(fw.EXPERIMENTS) and set(t.model)==set(fw.MODELS) and t.mid_year.eq(2090).all()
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
    old=pd.read_csv(D/'fig5-raw/fig5_trajectories.csv').query('mid_year==2090')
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
    matrix=pd.read_csv(D/'matrix_2x2_comparison.csv').query('hydro and (cell=="A" or (cell=="D" and road=="all"))').set_index(['cell','endpoint'])
    def aligned(file,col):
        a=pd.read_parquet(file,columns=['wb_id',col]).set_index('wb_id')[col]
        assert a.index.is_unique and set(a.index)==set(inv.index) and a.notna().all()
        return a
    roads=aligned(D/'grip4-vector-distances.parquet','road_vec_all_km')
    lines=aligned(G/'gmwid-distances.parquet','2026_gmwid_line')
    towns=aligned(popfile,'landscan')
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
        p=pop<=10+fw.POP_ALLOWANCE_KM
        p20=pop<=20+fw.POP_ALLOWANCE_KM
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
            l3=(l2*v['tech']*ok*dev*uptime*road*grid*p).sum()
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
                            capex_usd_kw=cap,l3_twh=l3,**s))
    checks['max_abs_error_8factor_twh']=max(errors)
    print(pd.DataFrame(out)[['endpoint','variant','l3_twh','access_loss','cost_loss','access_cost','road_grid_cost']].to_string(index=False),flush=True)
    print(pd.DataFrame(unlock).to_string(index=False),flush=True)
    return out,unlock

def main():
    inv,terms=baseline()
    checks={}
    economics,unlock=compare(inv,terms,checks)
    data=dict(d_economic=economics,unlock20=unlock,llm_bias=bias(),fig5=future(inv,checks))
    frame=pd.concat([pd.DataFrame(rows).assign(section=k) for k,rows in data.items()],ignore_index=True)
    assert len(frame)==41
    frame[['section']+[col for col in frame if col!='section']].to_csv(D/(stem+'.csv'),index=False)
    data['checks']=checks
    data['metadata']=dict(units='Energy and Shapley losses in TWh/year. Ratios dimensionless. Bias in score units.',
        present='core restricted, hydro linked. A raster + 2016, D GRIP4 1-5 + GMWID line. Grid 25 km. Population includes 0.95 km allowance.',
        unlock='Sole population lock is the total unlocked by removing population alone. Both-required sites require both thresholds to change.',
        bias='Codex minus Claude. National includes two fields per country with equal weights.',
        fig5='2081-2100 lower, original raster and 2016 grid, full effectiveness and continued road growth. Gains relative to same-model static L3, averaged over three ESMs then four SSPs. Anchored gain scales each model by current R over historical R before averaging. Rules conservative=fixed-width, expected=primary probability, bound=upper-bound scaling.')
    (D/(stem+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(checks)

def archive():
    from hashlib import sha256
    data=json.loads((D/(stem+'.json')).read_text())
    flat=pd.read_csv(D/(stem+'.csv'),float_precision='round_trip')
    for section in ['d_economic','unlock20','llm_bias','fig5']:
        written=flat[flat.section==section].to_dict('records')
        assert len(written)==len(data[section])
        for a,b in zip(data[section],written):
            for k,z in a.items():
                if isinstance(z,str): assert b[k]==z
                else: match(float(b[k]),z,1e-12)
    thresholds=pd.read_csv(fw.NEW/'counterfactual/access_threshold_curves_endpoints.csv').query('experiment=="current"')
    for r in data['unlock20']:
        if r['cell']=='A':
            e=r['endpoint']
            for key,tag,road,pop in [('road_only_20_twh','road',20,10),('pop_only_20_twh','population',10,20),('joint_20_twh','all',20,20)]:
                gain,=thresholds.query('endpoint==@e and relaxed==@tag and road_km==@road and grid_km==25 and population_km==@pop').gain
                match(gain,r[key],1e-6)
    print('PASS: CSV/JSON 41 rows, 6 historical A corridor gains.')
    heading='## 路线 A 补算核验'
    body=[heading,'D 使用 2026 GMWID 线路、GRIP4 矢量 1–5 类和水电替代条件。以下成对数值按下端 / 上端排列，能量单位为 TWh/年。共 18 组经济组合，基准成本逐行误差为零，八因子损失经独立积分复核，最大差 %.3g TWh/年。'%data['checks']['max_abs_error_8factor_twh'],
          '**成本主导的条件**。D 在统一 WACC 12%% 时两端的成本损失均超过三项接入损失。CAPEX 为 1,200 美元/kW 时，下端接入略高，上端成本略高。只计道路和电网时，这两个情景均由成本主导。'.replace('%%','%')]
    def pair(rows,key,n=4):
        return ' / '.join(f'{r[key]:.{n}f}' for r in sorted(rows,key=lambda x:x['endpoint']))
    econ=data['d_economic']
    lines=['| D 情景 | L3 | 接入损失 | 成本损失 | 接入/成本 | 路电/成本 |','|---|---|---|---|---|---|']
    for name in ('reference','WACC12','CAPEX1200'):
        rr=[r for r in econ if r['variant']==name]
        lines.append('| '+' | '.join([name]+[pair(rr,k) for k in ['l3_twh','access_loss','cost_loss','access_cost','road_grid_cost']])+' |')
    body.append('\n'.join(lines))
    lines=['| 20 km 增量 | 仅放宽道路 | 仅放宽人口 | 须同时放宽才释放 | 联合放宽合计 | 仅人口锁定总量 |','|---|---|---|---|---|---|']
    for cell in ['A','D']:
        rr=[r for r in data['unlock20'] if r['cell']==cell]
        lines.append('| '+' | '.join([cell]+[pair(rr,k,3) for k in ['road_only_20_twh','pop_only_20_twh','both_required_20_twh','joint_20_twh','pop_sole_locked_twh']])+' |')
    body.append('\n'.join(lines))
    body.append('电网固定 25 km，人口保留 0.95 km 补偿。仅人口锁定总量指其他条件全满足时，完全移除人口门槛的增量，含超过 20 km 的部分。')
    labels=['生态','维护','国家','省级']
    body.append('有效配对均差按 Codex 减 Claude 计算，'+'，'.join(f"{label} {r['mean_bias']:+.8f}（{r['valid_pairs']} 对）" for label,r in zip(labels,data['llm_bias']))+'。国家层面 18 国各两项，先逐国平均结果相同。省级共抽取 232 个实体。')
    body.append('**Fig. 5 末期增量**。原图下端，2016 电网和栅格道路，2081–2100 年。表内为未锚定 / 已锚定，基准分别为 %.6f / %.6f。先对各模型按现状 L3 与其历史 L3 的比值锚定，再对三模型和四情景等权平均。'%(
              data['fig5'][0]['static_raw_twh'],data['fig5'][0]['static_anchored_twh']))
    lines=['| 扩张速率 | 固定宽度 | 概率法 | 上界缩放 |','|---|---|---|---|']
    for m in (1,2,2.5,3,10):
        by={r['distance_rule']:r for r in data['fig5'] if r['mult']==m}
        lines.append('| '+' | '.join([str(m)+'×']+[f"{by[k]['gain_raw_twh']:.4f} / {by[k]['gain_anchored_twh']:.4f}" for k in ('conservative','expected','bound')])+' |')
    body.append('\n'.join(lines))
    body.append('[全精度 JSON]('+stem+'.json) · [41 行 CSV]('+stem+'.csv) · [复算脚本]('+stem+'.py) · [核验日志](cross_sensitivity.log)')
    summ=D/'summary.md'
    before=summ.read_text().split('\n'+heading)[0].rstrip()
    summ.write_text(before+'\n\n'+'\n\n'.join(body)+'\n')
    manifest=D/'outputs.sha256'
    hashes={line.split('  ',1)[1]:line.split('  ',1)[0] for line in manifest.read_text().splitlines()}
    for name in ['summary.md',stem+'.py',stem+'.json',stem+'.csv']:
        hashes[name]=sha256((D/name).read_bytes()).hexdigest()
    manifest.write_text(''.join(hashes[k]+'  '+k+'\n' for k in sorted(hashes)))

if __name__=='__main__':
    main()
    archive()
