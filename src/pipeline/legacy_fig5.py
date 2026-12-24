"""Historical road-multiple experiment. Uses bundled aggregates or staged waterbody partitions."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

PACES = (.1, .25, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10.)
SSPS = dict(ssp126="SSP1", ssp245="SSP2", ssp370="SSP3", ssp585="SSP5")
MODELS = ("MPI-ESM1-2-LR", "MRI-ESM2-0", "UKESM1-0-LL")
YEARS = range(2030, 2100, 10)
KEY = ["model", "experiment", "mid_year", "mult"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(table, key):
    indexed = table.set_index(key)
    check(indexed.index.is_unique, f"duplicates in {key}")
    return indexed


def rebuild(inventory, projections, roots):
    """Re-evaluate the expected increments with linear road and grid additions."""
    inv = unique(pd.read_parquet(inventory), "wb_id")
    check(len(inv) == 199976, "incomplete inventory")
    s6 = unique(pd.read_csv(projections), "ISO3")
    def distance(name):
        return inv[name + "_km_v115"].to_numpy(float)
    ru, rl = distance("grip_road_distance_upper_bound"), distance("grip_road_distance_lower_bound")
    gu, gl = distance("osm_powerline_sample_distance"), distance("osm_powerline_distance_lower_bound")
    hyd = inv.grand_hydropower_evidence.fillna(False).to_numpy(bool)
    def probability(u, l, threshold, growth):
        return np.clip((threshold * growth - l) / np.maximum(u-l, 1e-9), 0., 1.)
    def road(g):
        return probability(ru, rl, 10., g)
    def grid(g):
        return np.where(hyd, 1., probability(gu, gl, 25., g))
    r0, g0 = road(1.), grid(1.)
    formal = (ru <= 10.) & ((gu <= 25.) | hyd)
    rows = []
    for root in roots:
        pop = pd.read_parquet(root / "population/population_gate.parquet",
                              columns=["wb_id", "ssp", "year", "future_pass_delta_method"])
        for path in sorted((root / "constraints/full_scenario/waterbody_partitions").glob("*__ssp*__*__central.parquet")):
            model, exp, window, _ = path.stem.split("__")
            ssp = SSPS[exp]
            year = int(window[:4]) + 9
            z = unique(pop[(pop.ssp == ssp) & (pop.year == year)], "wb_id")
            p = z.loc[inv.index, "future_pass_delta_method"].to_numpy(bool)
            t = unique(pd.read_parquet(path, filters=[("protection","==","core"),("endpoint","==","lower"),
                                ("missing_case","==","restricted")], columns=["wb_id","L2_gwh","L3_gwh",
                                "depth_pass","wind_structural_pass","adjusted_cost_usd_mwh",
                                "development_area_fraction","wind_downtime_share"]), "wb_id").loc[inv.index]
            unit = (t.L2_gwh * t.depth_pass * t.wind_structural_pass * (t.adjusted_cost_usd_mwh <= 100.)
                    * t.development_area_fraction * (1.-t.wind_downtime_share.astype(float))).to_numpy()/1000
            eligible = unit * p
            np.testing.assert_allclose(eligible * formal, t.L3_gwh/1000, atol=1e-10, rtol=0)
            frozen = (eligible * formal).sum()
            rates = ((s6[ssp]-s6.present_km)/(35*s6.present_km)).clip(lower=0.)
            world = max(0., (s6[ssp].sum()-s6.present_km.sum())/(35*s6.present_km.sum()))
            rate = inv.country_iso3_v117.map(rates).fillna(world).to_numpy(float)
            for mult in PACES:
                gr = 1. + mult*rate*(year-2020)
                gg = (77.1 + mult*(year-2021))/77.1
                r, g = road(gr), grid(gg)
                # Two-player Shapley values averaged over both orders.
                dr = (eligible*(r-r0)*(g+g0)/2).sum()
                dg = (eligible*(g-g0)*(r+r0)/2).sum()
                l3 = frozen + (eligible*(r*g-r0*g0)).sum()
                rows.append(dict(model=model, experiment=exp, window=window, mid_year=year, mult=mult,
                                 R=frozen, L3=l3, gain_road=dr, gain_grid=dg,
                                 road_factor_mean=np.average(gr,weights=unit+1e-12), grid_factor=gg, A=unit.sum()))
            print("recomputed", path.stem, flush=True)
    return pd.DataFrame(rows)


def reproduce(aggregates, output, raw=None):
    cf = pd.read_csv(aggregates / "bottleneck_counterfactual.csv")
    bundled = pd.read_csv(aggregates / "infrastructure_multiples_v18.csv")
    expected = pd.MultiIndex.from_product([MODELS, list(SSPS), YEARS, PACES], names=KEY)
    def ordered(frame):
        q = unique(frame, KEY)
        check(len(q)==len(expected) and expected.isin(q.index).all(), "incomplete 3 x 4 x 7 x 15 product")
        return q.loc[expected].reset_index()
    ref = ordered(bundled)
    t = ref.copy() if raw is None else ordered(raw)
    err = {}
    for col in ["R","A","L3","gain_road","gain_grid","grid_factor","road_factor_mean"]:
        err[col] = float((ref[col]-t[col]).abs().max())
        np.testing.assert_allclose(t[col], ref[col], atol=1e-6,rtol=0.)
    np.testing.assert_allclose(t.L3-t.R, t.gain_road+t.gain_grid, atol=1e-8, rtol=0.)
    check((t.L3<=t.A+1e-6).all() and (t.L3>=t.R-1e-6).all(), "potential bounds")
    check((t.groupby(KEY[:3]).L3.diff().dropna()>=-1e-8).all(),"pace ordering")
    cur, = cf[cf.experiment=="current"].to_dict("records")
    hist = unique(cf[cf.experiment=="historical"], "model")
    future = cf[cf.experiment.isin(SSPS)][KEY[:3]+["window","L2","A","R"]]
    t = t.merge(future, on=KEY[:3]+["window"], suffixes=("","_cf"),validate="many_to_one")
    check(len(t)==1260,"window mismatch")
    for col in ["R","A"]:
        np.testing.assert_allclose(t[col],t[col+"_cf"],atol=1e-6,rtol=0)
    for col in ["L2","A","R","L3","gain_road","gain_grid"]:
        anchor = col if col in ["L2","A"] else "R"
        t[col+"_anchored"] = t[col]*cur[anchor]/t.model.map(hist[anchor])
    t["gain"] = t.gain_road_anchored+t.gain_grid_anchored
    late = t[t.mid_year==2090]
    gains = late.groupby(["mult","experiment"]).gain.mean().unstack()
    gains["mean"] = gains.mean(axis=1)
    static = late[late.mult==1.].groupby("experiment")[["L2_anchored","A_anchored","R_anchored"]].mean()
    static.columns=["L2","L25","L3"]
    static.loc["mean"] = static.mean()
    static["locked"] = static.L25-static.L3
    static["locked_pct_L2"] = 100*static.locked/static.L2
    static["L25_per_current_L3"] = static.L25/cur["R"]
    static["locked_per_current_L3"] = static.locked/cur["R"]
    static["L25_per_same_year_L3"] = static.L25/static.L3
    m = static.loc["mean"]
    checks = [(gains.loc[p,"mean"], val) for p,val in [(1,228.4),(2.5,368.1),(3,401.5),(10,516.4)]]
    checks += [(m.locked_pct_L2,58.8),(static.L25_per_current_L3.min(),5.2),
               (static.L25_per_current_L3.max(),6.6),(m.locked_per_current_L3,4.7),(m.L25_per_same_year_L3,5.)]
    for value,target in checks:
        check(round(value,1)==target, f"rounded verification failed: {value} vs {target}")
    report = dict(mode="waterbody" if raw is not None else "bundled aggregates", rows=len(t),
                  max_errors_vs_release=err if raw is not None else None, static_mean=m.to_dict(),
                  gain_by_pace=gains["mean"].to_dict(), gain3_per_gain10_pct=100*gains.loc[3,"mean"]/gains.loc[10,"mean"])
    output.mkdir(exist_ok=True, parents=True)
    t.to_csv(output/"fig5_trajectories.csv",index=False)
    gains.to_csv(output/"fig5_gains_2090.csv")
    static.to_csv(output/"fig5_static_2090.csv")
    (output/"fig5_checks.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aggregates", type=Path, default=Path("data/legacy_2016_raster"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--inventory", type=Path)
    p.add_argument("--projections", type=Path)
    p.add_argument("--windows", type=Path, nargs="+")
    a = p.parse_args()
    args = (a.inventory,a.projections,a.windows)
    if any(args) and not all(args):
        p.error("provide --inventory, --projections and --windows together")
    print(json.dumps(reproduce(a.aggregates,a.output,rebuild(*args) if all(args) else None),indent=2))


if __name__=="__main__":
    main()
