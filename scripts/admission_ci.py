"""95% cluster-bootstrap intervals for the principal shortcut-admission results.

Samples from one participant (ADNI), ICU stay (sepsis) or county (drought) are resampled together,
as in split_audit.py. Rules share samples and attributions, so differences between rules (and between
the gap driver and its matched shortcut) are bootstrapped as paired per-sample differences.

  admission   Table 4: mean-rank admission of every shortcut configuration, full zoo
  rules       Table 6: each rule at 3/6 (strong temporal, full zoo), 3/4 (strong temporal, mean over the
              3-of-4 sub-zoos) and 1/6 (ADNI high-order medium / strong, full zoo), with the paired
              difference from the mean rank
  matched     Table 8: gap driver and matched temporal shortcut under the mean rank at coverages 3/6, 2/3,
              3/4 and 1, with the paired difference (driver minus shortcut); and the largest paired
              difference over all rules and coverages (Appendix C.6)

The point estimates must reproduce results/aggregator_check/full_zoo.csv and
results/consensus_checks/matched_subzoo.csv; the script stops if they do not.

Run from the repository root after the analyze stage of all three cohorts, gap_driver.py analyze,
aggregator_check.py and consensus_checks.py (CPU, ~10 min):
    python scripts/admission_ci.py      # prints tables; writes results/admission_ci/*.csv and output.txt
"""
import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd

from consensus_bench.attribution import rank_normalize, seed_mean
from consensus_bench.design import (CACHE_DIR, GAP_WORLD, LINEAGE, MATCHED, RESULTS_ROOT, RUNS_ROOT, SEEDS,
                                    SHORTCUT_CONFIGS as CONFIGS, gate_zoo)
from consensus_bench.experiments import load_attr
from consensus_bench.pipeline import pipeline_for
from consensus_bench.store import RunStore
from consensus_bench.voting import K, aggregate, cohort_runs, copeland_admits

N_BOOT = 2000
RULES = ['mean rank', 'median rank', 'top-k votes', 'mean score', 'unanimity', 'copeland']
RULES_MATCHED = ['mean rank', 'lineage mean', 'median rank', 'top-k votes', 'mean score', 'unanimity']


def admits(rule, imps, ranks, members, j):
    """Per sample: is group j in the top K under `rule` over `members`? (same code paths as the analysis)"""
    if rule == 'unanimity':
        R = np.stack([ranks[m] for m in members])
        return (np.argsort(-R, axis=2)[:, :, :K] == j).any(axis=2).all(axis=0)
    if rule == 'copeland':
        return copeland_admits(ranks, members, j)
    if rule == 'lineage mean':
        by = {}
        for m in members:
            by.setdefault(LINEAGE[m], []).append(ranks[m])
        cons = np.mean([np.mean(v, axis=0) for v in by.values()], axis=0)
    else:
        cons = aggregate(rule, imps, ranks, members)
    return (np.argsort(-cons, axis=1)[:, :K] == j).any(axis=1)


def subzoo_mean(rule, imps, ranks, zoo, users, j, coverage):
    """Per sample: admission averaged over every sub-zoo (>= 3 models) with the given coverage."""
    vals = [admits(rule, imps, ranks, list(s), j).astype(float)
            for size in range(3, len(zoo) + 1) for s in combinations(zoo, size)
            if round(sum(m in users for m in s) / size, 3) == coverage]
    return np.mean(vals, axis=0)


def boot(cols, pid, seed=0):
    """cols: {name: per-sample array}; returns {name: (mean, lo, hi)} with cluster resampling."""
    uniq, inv = np.unique(np.asarray(pid), return_inverse=True)
    names = list(cols)
    V = np.stack([np.asarray(cols[k], float) for k in names], axis=1)          # [N, Q]
    S = np.zeros((len(uniq), len(names)))
    np.add.at(S, inv, V)
    n = np.bincount(inv, minlength=len(uniq)).astype(float)
    W = np.random.default_rng(seed).multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=N_BOOT)
    est = (W @ S) / (W @ n)[:, None]                                            # [B, Q]
    lo, hi = np.percentile(est, [2.5, 97.5], axis=0)
    return {k: (float(V[:, i].mean()), float(lo[i]), float(hi[i])) for i, k in enumerate(names)}


def cluster_ids(ds, runs_root, cache):
    """Cluster (participant / stay / county) of every test sample, in the benchmark's sample order."""
    p = pipeline_for(ds, runs_root=runs_root, cache=cache, bench_seeds=SEEDS)
    return np.asarray(p.planted_truth(p.calibration()['signal']).real['test'].patient_id)


def world(st, stage, cid, zoo):
    a = load_attr(st, stage, cid, zoo, SEEDS)
    fam = 'temporal' if stage == 'gapdriver' else cid.split('_')[0]
    j = a['_groups'].index(f'shortcut_{fam}')
    imps = {m: np.abs(seed_mean(a[m])) for m in zoo}
    return imps, {m: rank_normalize(v) for m, v in imps.items()}, j


def cohort_tables(ds, runs, cfg_real, pid):
    """Rows of the four tables for one cohort."""
    rows_adm, rows_rules, rows_match, rows_maxdiff = [], [], [], []
    st = RunStore(runs)
    zoo = gate_zoo(runs, cfg_real)
    usage = pd.read_csv(os.path.join(runs, 'analysis', 'usage_test.csv'))
    users_of = {cid: set(usage[(usage.config == cid) & usage.uses].model) for cid in CONFIGS}
    W = {cid: world(st, 'benchmark', cid, zoo) for cid in CONFIGS}
    assert len(pid) == next(iter(W['universal_weak'][0].values())).shape[0], 'sample count mismatch'

    # Table 4: mean rank, full zoo, every configuration
    cols = {cid: admits('mean rank', W[cid][0], W[cid][1], zoo, W[cid][2]) for cid in CONFIGS}
    for cid, (m, lo, hi) in boot(cols, pid).items():
        rows_adm.append({'dataset': ds, 'config': cid, 'users': len(users_of[cid] & set(zoo)),
                         'admitted': m, 'lo': lo, 'hi': hi})

    # Table 6: rules at three coverages, with paired differences from the mean rank
    cells = [('3/6 full zoo', 'temporal_strong', None)] + [('3/4 sub-zoos', 'temporal_strong', 0.75)]
    if ds == 'adni':
        cells += [('1/6 full zoo, medium', 'highorder_medium', None), ('1/6 full zoo, strong', 'highorder_strong', None)]
    for label, cid, cov in cells:
        imps, ranks, j = W[cid]
        per = {r: (admits(r, imps, ranks, zoo, j).astype(float) if cov is None
                   else subzoo_mean(r, imps, ranks, zoo, users_of[cid], j, cov)) for r in RULES}
        cols = dict(per)
        cols.update({f'{r} - mean rank': per[r] - per['mean rank'] for r in RULES if r != 'mean rank'})
        b = boot(cols, pid)
        for r in RULES:
            d = b.get(f'{r} - mean rank', (0.0, 0.0, 0.0))
            rows_rules.append({'dataset': ds, 'cell': label, 'rule': r, 'admitted': b[r][0], 'lo': b[r][1],
                               'hi': b[r][2], 'diff_vs_mean_rank': d[0], 'diff_lo': d[1], 'diff_hi': d[2]})

    # Table 8 and Appendix C.6: gap driver vs matched shortcut, paired by sample
    gu = pd.read_csv(os.path.join(runs, 'analysis', 'gapdriver', 'usage.csv'))
    readers = set(gu[gu.uses].model)
    gw = world(st, 'gapdriver', GAP_WORLD, zoo)
    sw = W[MATCHED[ds]]
    assert readers & set(zoo) == users_of[MATCHED[ds]] & set(zoo), 'readers differ from the shortcut users'
    covs = sorted({round(sum(m in readers for m in s) / len(s), 3)
                   for size in range(3, len(zoo) + 1) for s in combinations(zoo, size)})
    cols = {}
    for r in RULES_MATCHED:
        for cov in covs:
            dvr = subzoo_mean(r, gw[0], gw[1], zoo, readers, gw[2], cov)
            sct = subzoo_mean(r, sw[0], sw[1], zoo, readers, sw[2], cov)
            cols[(r, cov, 'driver')], cols[(r, cov, 'shortcut')], cols[(r, cov, 'diff')] = dvr, sct, dvr - sct
    # Table 8's 3/6 column is the full zoo alone (Table C6's 0.5 also pools the 2-of-4 sub-zoos)
    dvr = admits('mean rank', gw[0], gw[1], zoo, gw[2]).astype(float)
    sct = admits('mean rank', sw[0], sw[1], zoo, sw[2]).astype(float)
    cols[('full', 'driver')], cols[('full', 'shortcut')], cols[('full', 'diff')] = dvr, sct, dvr - sct
    b = boot(cols, pid)
    for r in RULES_MATCHED:
        for cov in covs:
            rows_maxdiff.append({'dataset': ds, 'rule': r, 'coverage': cov, 'driver': b[(r, cov, 'driver')][0],
                                 'shortcut': b[(r, cov, 'shortcut')][0], 'diff': b[(r, cov, 'diff')][0],
                                 'diff_lo': b[(r, cov, 'diff')][1], 'diff_hi': b[(r, cov, 'diff')][2]})
    for cov in ['3/6 full zoo', 0.667, 0.75, 1.0]:
        key = (lambda k: ('full', k)) if cov == '3/6 full zoo' else (lambda k: ('mean rank', cov, k))
        rows_match.append({'dataset': ds, 'coverage': cov,
                           **{f'{k}{s}': v for k in ('driver', 'shortcut', 'diff')
                              for s, v in zip(('', '_lo', '_hi'), b[key(k)])}})
    return rows_adm, rows_rules, rows_match, rows_maxdiff


def check_point_estimates(A, D, results):
    """The bootstrap's point estimates must equal the stored admission tables."""
    F = pd.read_csv(os.path.join(results, 'aggregator_check', 'full_zoo.csv'))
    f = F[F.aggregator == 'mean rank'].set_index(['dataset', 'config']).admitted
    idx = A.set_index(['dataset', 'config']).index
    assert np.allclose(A.set_index(['dataset', 'config']).admitted, f.loc[idx]), 'Table 4'
    MS = pd.read_csv(os.path.join(results, 'consensus_checks', 'matched_subzoo.csv'))
    ms = MS.groupby(['dataset', 'feature', 'coverage', 'rule']).admitted.mean()
    for _, x in D.iterrows():
        assert np.isclose(x.driver, ms[(x.dataset, 'gap driver', x.coverage, x.rule)], atol=1e-9), 'matched driver'
        assert np.isclose(x.shortcut, ms[(x.dataset, 'temporal shortcut', x.coverage, x.rule)], atol=1e-9), \
            'matched shortcut'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--cache', default=CACHE_DIR, help='folder with the prepared arrays')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder of the result tables (read: aggregator_check, '
                    'consensus_checks; written: admission_ci)')
    args = ap.parse_args()

    rows = [[], [], [], []]
    for ds, (runs, cfg_real) in cohort_runs(args.runs_root).items():
        pid = cluster_ids(ds, args.runs_root, args.cache)
        for acc, new in zip(rows, cohort_tables(ds, runs, cfg_real, pid)):
            acc.extend(new)
        print(f'[{ds}] done')
    A, R, M, D = (pd.DataFrame(x) for x in rows)
    check_point_estimates(A, D, args.results)

    lines = []

    def say(s):
        print(s)
        lines.append(s)

    say('point estimates match the stored results')
    pd.set_option('display.width', 250)
    fmt = lambda m, lo, hi: f'{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]'
    say('\nTABLE 4: mean-rank admission, full zoo, % [95% CI]')
    A['ci'] = [fmt(*v) for v in A[['admitted', 'lo', 'hi']].values]
    say(A.pivot(index='config', columns='dataset', values='ci').to_string())
    say('\nTABLE 6: admission % [95% CI]; difference from mean rank, percentage points [95% CI]')
    R['ci'] = [fmt(*v) for v in R[['admitted', 'lo', 'hi']].values]
    R['diff'] = [fmt(*v) for v in R[['diff_vs_mean_rank', 'diff_lo', 'diff_hi']].values]
    say(R[['dataset', 'cell', 'rule', 'ci', 'diff']].to_string(index=False))
    say('\nTABLE 8: gap driver vs matched shortcut, mean rank, % [95% CI]')
    for c in ('driver', 'shortcut', 'diff'):
        M[c + '_ci'] = [fmt(*v) for v in M[[c, c + '_lo', c + '_hi']].values]
    say(M[['dataset', 'coverage', 'driver_ci', 'shortcut_ci', 'diff_ci']].to_string(index=False))
    say('\nC.6: driver minus shortcut over all rules and coverages')
    say(f"  largest point difference {D['diff'].max():+.4f}; largest upper bound {D.diff_hi.max():+.4f}; "
        f"smallest point difference {D['diff'].min():+.4f}")
    say(D.sort_values('diff_hi', ascending=False).head(5).round(4).to_string(index=False))

    out = os.path.join(args.results, 'admission_ci')
    os.makedirs(out, exist_ok=True)
    A.drop(columns='ci').to_csv(os.path.join(out, 'table4_mean_rank.csv'), index=False)
    R.drop(columns=['ci', 'diff']).to_csv(os.path.join(out, 'table6_rules.csv'), index=False)
    M.drop(columns=[c for c in M if c.endswith('_ci')]).to_csv(os.path.join(out, 'table8_matched.csv'), index=False)
    D.to_csv(os.path.join(out, 'matched_all_rules.csv'), index=False)
    with open(os.path.join(out, 'output.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
