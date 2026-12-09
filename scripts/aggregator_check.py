"""
Does the consensus failure boundary depend on how explanations are combined?

Recomputes shortcut admission (active shortcut in the consensus top-k, k = 4) under five
aggregators, from the stored seed-averaged attributions (no retraining):
    mean rank        the paper's consensus: mean of per-member rank-normalised importances
    lineage mean     mean rank within lineages first (trees | attention/state-space | ODE | additive)
    mean score       mean of per-member importances normalised to sum to 1 per sample
    median rank      median of per-member rank-normalised importances
    top-k votes      number of members placing the group in their own top k (ties: mean rank)
    unanimity        the group is in the top k only if every member places it in its own top k
For each aggregator: admission in the full zoo per shortcut configuration, and the temporal
shortcut's sub-zoo admission by coverage (incl. the 3/6 vs 3/4 comparison on identical runs).

Run from the repository root after the analyze stage of all three cohorts (CPU, a few minutes):
    python scripts/aggregator_check.py        # prints tables; writes results/aggregator_check/*.csv
"""
import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd

from consensus_bench.attribution import rank_normalize, seed_mean
from consensus_bench.design import RESULTS_ROOT, RUNS_ROOT, SEEDS, SHORTCUT_CONFIGS as CONFIGS, gate_zoo
from consensus_bench.experiments import load_attr
from consensus_bench.store import RunStore
from consensus_bench.voting import AGGS, admission, cohort_runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder for the result tables')
    args = ap.parse_args()
    full_rows, sub_rows = [], []
    for ds, (runs, cfg_real) in cohort_runs(args.runs_root).items():
        st = RunStore(runs)
        zoo = gate_zoo(runs, cfg_real)          # same member order as the analysis (exact ties)
        usage = pd.read_csv(os.path.join(runs, 'analysis', 'usage_test.csv'))
        for cid in CONFIGS:
            fam = cid.split('_')[0]
            a = load_attr(st, 'benchmark', cid, zoo, SEEDS)
            j = a['_groups'].index(f'shortcut_{fam}')
            imps = {m: np.abs(seed_mean(a[m])) for m in zoo}
            ranks = {m: rank_normalize(v) for m, v in imps.items()}
            users = set(usage[(usage.config == cid) & usage.uses].model)
            for agg in AGGS:
                full_rows.append({'dataset': ds, 'config': cid, 'aggregator': agg,
                                  'coverage': f'{len(users & set(zoo))}/{len(zoo)}',
                                  'admitted': admission(agg, imps, ranks, zoo, j)})
                if fam != 'temporal' or agg == 'lineage mean':
                    continue
                for size in range(3, len(zoo) + 1):
                    for sub in combinations(zoo, size):
                        n_u = sum(m in users for m in sub)
                        sub_rows.append({'dataset': ds, 'config': cid, 'aggregator': agg,
                                         'coverage': round(n_u / size, 3),
                                         'admitted': admission(agg, imps, ranks, list(sub), j)})

    F = pd.DataFrame(full_rows)
    S = pd.DataFrame(sub_rows)
    pd.set_option('display.width', 220)
    print('FULL ZOO: admission per configuration')
    print(F.pivot_table(index=['dataset', 'config', 'coverage'], columns='aggregator', values='admitted')[AGGS]
          .round(2).to_string())
    print('\nSUB-ZOOS: temporal shortcut, admission by coverage (mean over strengths and sub-zoos)')
    print(S.pivot_table(index=['dataset', 'coverage'], columns='aggregator', values='admitted')
          [[a for a in AGGS if a != 'lineage mean']].round(2).to_string())
    out = os.path.join(args.results, 'aggregator_check')
    os.makedirs(out, exist_ok=True)
    F.to_csv(os.path.join(out, 'full_zoo.csv'), index=False)
    S.to_csv(os.path.join(out, 'subzoo_temporal.csv'), index=False)


if __name__ == '__main__':
    main()
