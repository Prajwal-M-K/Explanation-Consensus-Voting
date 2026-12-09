"""How the size k of the consensus top-k changes the cutoff d, the switch point c*,
and mean-rank admission. Recomputes, from the saved benchmark attributions, for k = 3, 4, 5:

  d, n, u and the median c* = (d - n) / (u - n)        (clean n and d, as in rank_decomposition.py)
  observed sub-zoo admission (every subset of >= 3 models; mean-rank consensus; ties broken against
  the shortcut, as in the analysis) and the formula's prediction, with MAE and correlation
  full-zoo admission of each shortcut configuration

k = 4 must reproduce results/rank_decomposition/params.csv and fit.csv (sanity check).

Run from the repository root after the analyze stage (CPU, a few minutes):
    python scripts/topk_sensitivity.py      # prints tables; writes results/topk_sensitivity/*.csv
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

from consensus_bench.attribution import rank_normalize, seed_mean
from consensus_bench.design import RESULTS_ROOT, RUNS_ROOT, SEEDS, SHORTCUT_CONFIGS as CONFIGS, gate_zoo
from consensus_bench.experiments import load_attr
from consensus_bench.store import RunStore
from consensus_bench.voting import cohort_runs

KS = [3, 4, 5]


def admitted(cons, j, k):
    """Shortcut j in the top k; ties are broken against the shortcut (shortcut groups come last)."""
    others = np.delete(cons, j, axis=1)
    return (others >= cons[:, [j]]).sum(axis=1) < k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder for the result tables')
    args = ap.parse_args()
    params, curve, full = [], [], []
    for ds, (runs, cfg_real) in cohort_runs(args.runs_root).items():
        zoo = gate_zoo(runs, cfg_real)
        st = RunStore(runs)
        usage = pd.read_csv(os.path.join(runs, 'analysis', 'usage_test.csv'))
        clean = load_attr(st, 'benchmark', 'clean', zoo, SEEDS)
        names = clean['_groups']
        rc = {m: rank_normalize(np.abs(seed_mean(clean[m]))) for m in zoo}
        cons_clean = np.mean([rc[m] for m in zoo], axis=0)
        subsets = [s for r in range(3, len(zoo) + 1) for s in itertools.combinations(zoo, r)]
        for cid in CONFIGS:
            fam = cid.split('_')[0]
            j = names.index(f'shortcut_{fam}')
            users = [m for m in usage[(usage.config == cid) & usage.uses].model if m in zoo]
            if not users:
                continue
            a = load_attr(st, 'benchmark', cid, zoo, SEEDS)
            r = {m: rank_normalize(np.abs(seed_mean(a[m]))) for m in zoo}
            n = np.mean([rc[m][:, j] for m in zoo], axis=0)
            u = np.mean([r[m][:, j] for m in users], axis=0)
            for k in KS:
                d = -np.sort(-np.delete(cons_clean, j, axis=1), axis=1)[:, k - 1]
                with np.errstate(divide='ignore', invalid='ignore'):
                    cstar = np.where(u > n, (d - n) / (u - n), np.inf)
                params.append({'dataset': ds, 'config': cid, 'k': k, 'G': len(names), 'users': len(users),
                               'n': n.mean(), 'd': d.mean(), 'u': u.mean(), 'median_cstar': float(np.median(cstar))})
                full.append({'dataset': ds, 'config': cid, 'k': k, 'coverage': round(len(users) / len(zoo), 3),
                             'admitted_full_zoo': admitted(np.mean([r[m] for m in zoo], axis=0), j, k).mean()})
                obs = {}
                for s in subsets:
                    c = round(sum(m in users for m in s) / len(s), 3)
                    obs.setdefault(c, []).append(admitted(np.mean([r[m] for m in s], axis=0), j, k).mean())
                for c, v in sorted(obs.items()):
                    curve.append({'dataset': ds, 'config': cid, 'k': k, 'coverage': c, 'observed': float(np.mean(v)),
                                  'predicted': float((c > cstar).mean())})

    P, C, F = pd.DataFrame(params), pd.DataFrame(curve), pd.DataFrame(full)
    C['error'] = C.predicted - C.observed
    pd.set_option('display.width', 220)
    print('CUTOFF d AND NOISE LEVEL n (clean), MEDIAN c* -- strong temporal shortcut')
    print(P[P.config == 'temporal_strong'].round(3).to_string(index=False))
    print('\nFIT BY k (predicted vs observed sub-zoo admission, all configurations)')
    for (k, ds), g in C.groupby(['k', 'dataset']):
        print(f"  k={k} {ds:8s} points {len(g):3d}  MAE {g.error.abs().mean():.3f}  r {np.corrcoef(g.predicted, g.observed)[0, 1]:.3f}")
    print('\nSTRONG TEMPORAL SHORTCUT: observed sub-zoo admission by coverage and k')
    T = C[C.config == 'temporal_strong'].pivot_table(index=['dataset', 'coverage'], columns='k', values='observed')
    print(T.round(3).to_string())
    print('\nSWITCH: smallest coverage with observed admission >= 0.5 (strong temporal)')
    for (ds, k), g in C[C.config == 'temporal_strong'].groupby(['dataset', 'k']):
        hit = g[g.observed >= 0.5].coverage
        print(f"  {ds:8s} k={k}  switch {hit.min() if len(hit) else 'none'}")
    print('\nFULL ZOO ADMISSION BY k')
    print(F.pivot_table(index=['dataset', 'config', 'coverage'], columns='k', values='admitted_full_zoo').round(3).to_string())

    out = os.path.join(args.results, 'topk_sensitivity')
    os.makedirs(out, exist_ok=True)
    P.to_csv(os.path.join(out, 'params.csv'), index=False)
    C.to_csv(os.path.join(out, 'fit.csv'), index=False)
    F.to_csv(os.path.join(out, 'full_zoo.csv'), index=False)


if __name__ == '__main__':
    main()
