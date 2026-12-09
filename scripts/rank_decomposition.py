"""The mean-rank voting formula, tested against the sub-zoo admission curves.

Because the mean-rank consensus averages scaled ranks, the shortcut's consensus rank for a sample is
    R_s = c * u + (1 - c) * n
with c the coverage, u the users' mean rank of the shortcut and n the non-users' mean rank. The shortcut
is admitted to the top k when R_s exceeds d, the k-th highest consensus rank among the other groups:
    admitted  <=>  c > c* = (d - n) / (u - n).
The relation is exact within one configuration. The empirical content is that n and d can be read off
the CLEAN configuration (where the carrier holds noise) and carried over:
    n  carrier slot's mean rank over all models, clean configuration
    d  k-th highest consensus rank among the other groups, clean configuration
    u  users' mean rank of the shortcut, shortcut configuration
Predicted admission at coverage c = share of samples with c > c*. The prediction is compared with the
observed sub-zoo admission, and the largest misses are listed ("where it breaks").

Also reports the temporal-shortcut flip at STRONG strength only (where ADNI has three users), under four
consensus rules.

Run from the repository root after the analyze stage (CPU, a few minutes):
    python scripts/rank_decomposition.py      # prints tables; writes results/rank_decomposition/*.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

from consensus_bench.attribution import rank_normalize, seed_mean
from consensus_bench.design import RESULTS_ROOT, RUNS_ROOT, SEEDS, SHORTCUT_CONFIGS as CONFIGS, gate_zoo
from consensus_bench.experiments import load_attr
from consensus_bench.store import RunStore
from consensus_bench.voting import K, cohort_runs


def complete(runs, zoo):
    """True when every model has a run for every configuration."""
    st = RunStore(runs)
    return all(st.exists('benchmark', c, m, s) for c in CONFIGS + ['clean'] for m in zoo for s in SEEDS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder for the result tables')
    args = ap.parse_args()
    curve, params = [], []
    for ds, (runs, cfg_real) in cohort_runs(args.runs_root).items():
        zoo = gate_zoo(runs, cfg_real)
        if not complete(runs, zoo) or not os.path.exists(os.path.join(runs, 'analysis', 'subzoo.csv')):
            print(f'[{ds}] benchmark or analysis incomplete for the zoo {zoo}; skipped')
            continue
        st = RunStore(runs)
        usage = pd.read_csv(os.path.join(runs, 'analysis', 'usage_test.csv'))
        sub = pd.read_csv(os.path.join(runs, 'analysis', 'subzoo.csv'))
        clean = load_attr(st, 'benchmark', 'clean', zoo, SEEDS)
        names = clean['_groups']
        rc = {m: rank_normalize(np.abs(seed_mean(clean[m]))) for m in zoo}
        cons = np.mean([rc[m] for m in zoo], axis=0)
        for cid in CONFIGS:
            fam = cid.split('_')[0]
            j = names.index(f'shortcut_{fam}')
            d = -np.sort(-np.delete(cons, j, axis=1), axis=1)[:, K - 1]
            n = np.mean([rc[m][:, j] for m in zoo], axis=0)
            users = [m for m in usage[(usage.config == cid) & usage.uses].model if m in zoo]
            if not users:
                continue
            a = load_attr(st, 'benchmark', cid, zoo, SEEDS)
            u = np.mean([rank_normalize(np.abs(seed_mean(a[m])))[:, j] for m in users], axis=0)
            with np.errstate(divide='ignore', invalid='ignore'):
                cstar = np.where(u > n, (d - n) / (u - n), np.inf)
            params.append({'dataset': ds, 'config': cid, 'users': len(users), 'zoo': len(zoo), 'u': u.mean(),
                           'u_sd': u.std(), 'share_u_ge_0.9': (u >= 0.9).mean(), 'n': n.mean(), 'd': d.mean(),
                           'median_cstar': float(np.median(cstar))})
            for c, o in sub[sub.config == cid].groupby('coverage').admitted.mean().items():
                curve.append({'dataset': ds, 'config': cid, 'coverage': round(c, 3), 'observed': o,
                              'predicted': float((c > cstar).mean())})

    P, C = pd.DataFrame(params), pd.DataFrame(curve)
    pd.set_option('display.width', 220)
    print(P.round(3).to_string(index=False))
    C['error'] = C.predicted - C.observed
    print('\nFIT (predicted vs observed sub-zoo admission)')
    for ds, g in C.groupby('dataset'):
        print(f"  {ds:8s} points {len(g):3d}  MAE {g.error.abs().mean():.3f}  r {np.corrcoef(g.predicted, g.observed)[0, 1]:.3f}")
    print(f"  all      points {len(C):3d}  MAE {C.error.abs().mean():.3f}  r {np.corrcoef(C.predicted, C.observed)[0, 1]:.3f}")
    print('\nLARGEST MISSES')
    print(C.reindex(C.error.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False))

    # temporal flip at strong strength only, four rules (from the aggregator_check results if present)
    agg = os.path.join(args.results, 'aggregator_check', 'subzoo_temporal.csv')
    if os.path.exists(agg):
        A = pd.read_csv(agg)
        A = A[(A.config == 'temporal_strong') & (A.coverage.round(3).isin([0.5, 0.75]))]
        print('\nTEMPORAL, STRONG: admission at coverage 0.5 (full zoo and 3+3 sub-zoos) and 0.75 (3 sequence + 1 static)')
        print(A.groupby(['dataset', 'coverage', 'aggregator']).admitted.mean().unstack().round(3).to_string())

    out = os.path.join(args.results, 'rank_decomposition')
    os.makedirs(out, exist_ok=True)
    P.to_csv(os.path.join(out, 'params.csv'), index=False)
    C.to_csv(os.path.join(out, 'fit.csv'), index=False)


if __name__ == '__main__':
    main()
