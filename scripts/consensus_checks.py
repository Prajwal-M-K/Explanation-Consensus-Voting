"""Seven checks on the stored runs (CPU, no training, a few minutes).

1. Displacement. When a rule admits the shortcut to the consensus top k, the group it pushes out is the
   one at position k + 1 of that rule's ranking. This reports, per configuration and rule, the admission
   rate and the share of samples where the pushed-out group is a true driver (for ADNI, a driver or a
   near-copy of one: the proxy-aware answer key). Full zoo for every configuration; sub-zoos by coverage
   for the temporal shortcut. Unanimity has no ranking beyond its certified set and is left out.
2. Matched comparison. The gap driver (a true driver read by the sequence models only) against the
   temporal shortcut at the strength where the readers rank the two alike (ADNI strong, sepsis and
   drought medium), under the five rules and the lineage-balanced mean rank, in every sub-zoo of at
   least three models; and the distribution of the readers' rank of each.
3. Coverage-only baseline for the voting formula. A step at coverage > 2/3 whose height is the observed
   admission at full coverage, compared with the formula on the same 132 (configuration, coverage) points.
   Also reported on the transition zone alone (0.5 < c < 1), where the saturated points are excluded.
4. Simulated voters at M = 6, 12, 24 and 48 (voting_sim.py settings): switch coverage of the mean and
   median rank and the formula's median switch point.
5. Copeland, a Condorcet-consistent rule: group g beats group h on a sample if more members rank g above
   h than h above g; a group's score is its wins plus half its ties, and ties in the score are broken by
   mean rank. Admission in the full zoo for every configuration, the temporal shortcut in every sub-zoo,
   and the gap driver against the matched temporal shortcut in every sub-zoo. (Kemeny-Young, the other
   Condorcet-consistent centroid rule, is NP-hard; with 13-18 groups per sample over thousands of samples
   and every sub-zoo it is not computed.)
6. Accuracy on the synthetic data: test C-index of each model's seed ensemble (iid test split) in the
   clean configuration, under the strong shortcuts and in the gap-driver world.
7. Tie-breaking. The analysis scripts break exact ties in a consensus score by group order (np.argsort),
   which places the shortcut groups, the last groups, last. This recomputes mean- and median-rank
   admission with tied places shared evenly (the expected admission under random tie-breaking), in the
   full zoo for every configuration and the gap driver, and in every sub-zoo of the temporal shortcut and
   the gap driver.

Run from the repository root after aggregator_check.py, rank_decomposition.py and gap_driver.py analyze:
    python scripts/consensus_checks.py                 # all checks; writes results/consensus_checks/*.csv
    python scripts/consensus_checks.py --checks 5 6 7  # selected checks only
"""
import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from consensus_bench.attribution import rank_normalize, seed_mean
from consensus_bench.design import LINEAGE, RESULTS_ROOT, RUNS_ROOT, SEEDS, SHORTCUT_CONFIGS as CONFIGS, gate_zoo
from consensus_bench.experiments import ensemble_eval, load_attr
from consensus_bench.store import RunStore
from consensus_bench.voting import K, admission, admitted_shared, aggregate, cohort_runs, copeland_admits

RANKED = ['mean rank', 'median rank', 'top-k votes', 'mean score']
RULES6 = ['mean rank', 'lineage mean', 'median rank', 'top-k votes', 'mean score', 'unanimity']
MATCHED = {'adni': 'temporal_strong', 'sepsis': 'temporal_medium', 'drought': 'temporal_medium'}
# answer key: the planted driver groups, plus (ADNI) the near-copies credited by the proxy-aware key
KEY = {'adni': ['csf', 'genetics', 'pet_composites', 'medial_temporal', 'cingulate_insula', 'frontal',
                'lateral_temporal', 'parietal', 'subcortical'],
       'sepsis': ['demographics', 'temperature_inflammation', 'respiratory', 'cardiovascular'],
       'drought': ['location', 'precipitation', 'temperature', 'humidity']}


def displacement(agg, imps, ranks, members, j, key):
    """(admitted, driver displaced) per sample under a ranked rule."""
    cons = aggregate(agg, imps, ranks, members)
    order = np.argsort(-cons, axis=1)
    adm = (order[:, :K] == j).any(axis=1)
    pushed = order[:, K]
    return adm, adm & np.isin(pushed, key)


def lineage_admission(ranks, members, j):
    by = {}
    for m in members:
        by.setdefault(LINEAGE[m], []).append(ranks[m])
    cons = np.mean([np.mean(v, axis=0) for v in by.values()], axis=0)
    return float((np.argsort(-cons, axis=1)[:, :K] == j).any(axis=1).mean())


def admission6(agg, imps, ranks, members, j):
    return lineage_admission(ranks, members, j) if agg == 'lineage mean' else \
        admission(agg, imps, ranks, members, j)


def check_displacement_and_matched(datasets):
    disp_full, disp_sub, matched, dist = [], [], [], []
    for ds, (runs, cfg_real) in datasets.items():
        st = RunStore(runs)
        zoo = gate_zoo(runs, cfg_real)
        usage = pd.read_csv(os.path.join(runs, 'analysis', 'usage_test.csv'))
        for cid in CONFIGS:
            fam = cid.split('_')[0]
            a = load_attr(st, 'benchmark', cid, zoo, SEEDS)
            names = a['_groups']
            j = names.index(f'shortcut_{fam}')
            key = [names.index(g) for g in KEY[ds]]          # raises if a key group is missing
            imps = {m: np.abs(seed_mean(a[m])) for m in zoo}
            ranks = {m: rank_normalize(v) for m, v in imps.items()}
            users = set(usage[(usage.config == cid) & usage.uses].model)
            for agg in RANKED:
                adm, lost = displacement(agg, imps, ranks, zoo, j, key)
                disp_full.append({'dataset': ds, 'config': cid, 'rule': agg,
                                  'coverage': f'{len(users & set(zoo))}/{len(zoo)}',
                                  'admitted': adm.mean(), 'driver_displaced': lost.mean()})
            if fam == 'temporal':
                for size in range(3, len(zoo) + 1):
                    for sub in combinations(zoo, size):
                        cov = round(sum(m in users for m in sub) / size, 3)
                        for agg in RANKED:
                            adm, lost = displacement(agg, imps, ranks, list(sub), j, key)
                            disp_sub.append({'dataset': ds, 'config': cid, 'rule': agg, 'coverage': cov,
                                             'admitted': adm.mean(), 'driver_displaced': lost.mean()})
            if cid == MATCHED[ds]:
                matched += sub_rows(ds, 'temporal shortcut', zoo, users, imps, ranks, j)
                dist.append(rank_dist(ds, 'temporal shortcut', zoo, users, ranks, j))
        # the gap driver
        g = load_attr(st, 'gapdriver', 'gap_w2', zoo, SEEDS)
        names = g['_groups']
        j = names.index('shortcut_temporal')
        gu = pd.read_csv(os.path.join(runs, 'analysis', 'gapdriver', 'usage.csv'))
        readers = set(gu[gu.uses].model)
        imps = {m: np.abs(seed_mean(g[m])) for m in zoo}
        ranks = {m: rank_normalize(v) for m, v in imps.items()}
        matched += sub_rows(ds, 'gap driver', zoo, readers, imps, ranks, j)
        dist.append(rank_dist(ds, 'gap driver', zoo, readers, ranks, j))
        print(f'[{ds}] done')
    return (pd.DataFrame(disp_full), pd.DataFrame(disp_sub), pd.DataFrame(matched), pd.DataFrame(dist))


def sub_rows(ds, feature, zoo, readers, imps, ranks, j):
    rows = []
    for size in range(3, len(zoo) + 1):
        for sub in combinations(zoo, size):
            cov = round(sum(m in readers for m in sub) / size, 3)
            for agg in RULES6:
                rows.append({'dataset': ds, 'feature': feature, 'size': size, 'coverage': cov, 'rule': agg,
                             'admitted': admission6(agg, imps, ranks, list(sub), j)})
    return rows


def rank_dist(ds, feature, zoo, readers, ranks, j):
    u = np.mean([ranks[m][:, j] for m in zoo if m in readers], axis=0)
    n = np.mean([ranks[m][:, j] for m in zoo if m not in readers], axis=0)
    q = np.quantile(u, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {'dataset': ds, 'feature': feature, 'readers': len(readers), 'u_mean': u.mean(), 'u_sd': u.std(),
            'u_q10': q[0], 'u_q25': q[1], 'u_q50': q[2], 'u_q75': q[3], 'u_q90': q[4],
            'share_u_ge_0.9': (u >= 0.9).mean(), 'n_mean': n.mean()}


def check_baseline(datasets, results):
    f = pd.read_csv(os.path.join(results, 'rank_decomposition', 'fit.csv'))
    full = f[f.coverage == 1.0].set_index(['dataset', 'config']).observed
    rows = []
    for c0 in (0.5, 0.6, 2 / 3, 0.75):
        h = np.array([full.get((d, c), 0.0) for d, c in zip(f.dataset, f.config)])
        pred = np.where(f.coverage > c0 + 1e-9, h, 0.0)
        err = np.abs(pred - f.observed)
        rows.append({'model': f'step at c > {c0:.3g}', 'mae': err.mean(),
                     **{f'mae_{d}': err[f.dataset == d].mean() for d in datasets},
                     'corr': np.corrcoef(pred, f.observed)[0, 1]})
    err = f.error.abs()
    rows.append({'model': 'formula', 'mae': err.mean(), **{f'mae_{d}': err[f.dataset == d].mean() for d in datasets},
                 'corr': np.corrcoef(f.predicted, f.observed)[0, 1]})
    # transition zone only: drop the saturated points (c <= 1/2, c = 1)
    t = (f.coverage > 0.5) & (f.coverage < 1.0)
    h = np.array([full.get((d, c), 0.0) for d, c in zip(f.dataset, f.config)])
    step = np.where(f.coverage > 2 / 3 + 1e-9, h, 0.0)
    for name, pred in (('step at c > 2/3', step), ('formula', f.predicted.to_numpy())):
        e = np.abs(pred - f.observed)[t]
        rows.append({'model': f'{name}, transition zone ({int(t.sum())} points)', 'mae': e.mean(),
                     **{f'mae_{d}': e[f.dataset[t] == d].mean() for d in datasets},
                     'corr': np.corrcoef(pred[t], f.observed[t])[0, 1]})
    return pd.DataFrame(rows), len(f)


# --- Copeland ---------------------------------------------------------------------------------------
def check_copeland(datasets):
    full, sub = [], []
    for ds, (runs, cfg_real) in datasets.items():
        st = RunStore(runs)
        zoo = gate_zoo(runs, cfg_real)
        usage = pd.read_csv(os.path.join(runs, 'analysis', 'usage_test.csv'))
        worlds = [(cid, 'benchmark', cid, set(usage[(usage.config == cid) & usage.uses].model)) for cid in CONFIGS]
        gu = pd.read_csv(os.path.join(runs, 'analysis', 'gapdriver', 'usage.csv'))
        worlds.append(('gap driver', 'gapdriver', 'gap_w2', set(gu[gu.uses].model)))
        for name, stage, cid, users in worlds:
            a = load_attr(st, stage, cid, zoo, SEEDS)
            fam = 'temporal' if stage == 'gapdriver' else cid.split('_')[0]
            j = a['_groups'].index(f'shortcut_{fam}')
            ranks = {m: rank_normalize(np.abs(seed_mean(a[m]))) for m in zoo}
            full.append({'dataset': ds, 'config': name, 'coverage': f'{len(users & set(zoo))}/{len(zoo)}',
                         'copeland': copeland_admits(ranks, zoo, j).mean(),
                         'mean rank': admission('mean rank', None, ranks, zoo, j),
                         'median rank': admission('median rank', None, ranks, zoo, j)})
            if fam == 'temporal':
                for size in range(3, len(zoo) + 1):
                    for s_ in combinations(zoo, size):
                        sub.append({'dataset': ds, 'config': name, 'size': size,
                                    'coverage': round(sum(m in users for m in s_) / size, 3),
                                    'copeland': copeland_admits(ranks, list(s_), j).mean()})
        print(f'[copeland] {ds} done')
    return pd.DataFrame(full), pd.DataFrame(sub)


# --- tie-breaking ------------------------------------------------------------------------------------
def check_ties(datasets):
    rows = []
    for ds, (runs, cfg_real) in datasets.items():
        st = RunStore(runs)
        zoo = gate_zoo(runs, cfg_real)
        usage = pd.read_csv(os.path.join(runs, 'analysis', 'usage_test.csv'))
        gu = pd.read_csv(os.path.join(runs, 'analysis', 'gapdriver', 'usage.csv'))
        worlds = [(c, 'benchmark', c, set(usage[(usage.config == c) & usage.uses].model)) for c in CONFIGS]
        worlds.append(('gap driver', 'gapdriver', 'gap_w2', set(gu[gu.uses].model)))
        for name, stage, cid, users in worlds:
            a = load_attr(st, stage, cid, zoo, SEEDS)
            fam = 'temporal' if stage == 'gapdriver' else cid.split('_')[0]
            j = a['_groups'].index(f'shortcut_{fam}')
            ranks = {m: rank_normalize(np.abs(seed_mean(a[m]))) for m in zoo}
            if fam == 'temporal':
                subs = [s_ for z in range(3, len(zoo) + 1) for s_ in combinations(zoo, z)]
            else:
                subs = [tuple(zoo)]
            for s_ in subs:
                R = np.stack([ranks[m] for m in s_])
                for rule, cons in (('mean rank', R.mean(axis=0)), ('median rank', np.median(R, axis=0))):
                    rows.append({'dataset': ds, 'config': name, 'size': len(s_), 'full': len(s_) == len(zoo),
                                 'coverage': round(sum(m in users for m in s_) / len(s_), 3), 'rule': rule,
                                 'by_order': float((np.argsort(-cons, axis=1)[:, :K] == j).any(axis=1).mean()),
                                 'shared': float(admitted_shared(cons, j).mean())})
        print(f'[ties] {ds} done')
    return pd.DataFrame(rows)


# --- accuracy on the synthetic data -----------------------------------------------------------------
ACC_WORLDS = [('clean', 'benchmark', 'clean'), ('universal strong', 'benchmark', 'universal_strong'),
              ('high-order strong', 'benchmark', 'highorder_strong'),
              ('temporal strong', 'benchmark', 'temporal_strong'), ('gap driver', 'gapdriver', 'gap_w2')]


def check_accuracy(datasets):
    rows = []
    for ds, (runs, cfg_real) in datasets.items():
        st = RunStore(runs)
        for m in gate_zoo(runs, cfg_real):
            for name, stage, cid in ACC_WORLDS:
                rows.append({'dataset': ds, 'model': m, 'world': name,
                             'cindex': ensemble_eval(st, stage, cid, m, SEEDS, split='test_iid')['cindex']})
    return pd.DataFrame(rows)


# --- simulated voters (same model and settings as voting_sim.py) --------------------------------
G = 16
BASE = dict(mu_d=2.0, mu_u=4.0, mu_n=-1.5)
SWEEPS = [('base', {})] + [(f'mu_d={v}', {'mu_d': v}) for v in (1.0, 3.0)] \
    + [(f'mu_u={v}', {'mu_u': v}) for v in (2.5, 6.0)] + [(f'mu_n={v}', {'mu_n': v}) for v in (0.0,)]


def check_voters(n_samples=4000):
    rows = []
    for M in (6, 12, 24, 48):
        Z = np.random.default_rng(0).standard_normal((M, n_samples, G))
        for name, over in SWEEPS:
            mu = {**BASE, **over}
            base = np.zeros(G)
            base[:K] = mu['mu_d']

            def ranks_with(nu):
                sc = Z + base
                sc[:nu, :, K] += mu['mu_u']
                sc[nu:, :, K] += mu['mu_n']
                return rankdata(sc, axis=2) / G
            R0 = ranks_with(0)
            n0 = R0[:, :, K].mean(0)
            d0 = np.sort(np.delete(R0.mean(0), K, axis=1), axis=1)[:, -K]
            u = ranks_with(M)[:, :, K].mean(0)
            cstar = (d0 - n0) / np.maximum(u - n0, 1e-9)
            sw = {'mean rank': np.nan, 'median rank': np.nan}
            for nu in range(M + 1):
                R = ranks_with(nu)
                for rule, cons in (('mean rank', R.mean(0)), ('median rank', np.median(R, 0) + 1e-6 * R.mean(0))):
                    hit = (np.argsort(-cons, axis=1)[:, :K] == K).any(axis=1).mean()
                    if np.isnan(sw[rule]) and hit >= 0.5:
                        sw[rule] = nu / M
            rows.append({'voters': M, 'setting': name, 'u': u.mean(), 'n': n0.mean(), 'd': d0.mean(),
                         'median_cstar': np.median(cstar), 'switch_mean_rank': sw['mean rank'],
                         'switch_median_rank': sw['median rank']})
        print(f'[voters] M = {M} done')
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checks', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder of the result tables')
    args = ap.parse_args()
    run = set(args.checks)
    datasets = cohort_runs(args.runs_root)
    out = os.path.join(args.results, 'consensus_checks')
    os.makedirs(out, exist_ok=True)
    pd.set_option('display.width', 220)
    if run & {1, 2}:
        displacement_and_matched(datasets, out)
    if 3 in run:
        B, npts = check_baseline(datasets, args.results)
        B.to_csv(os.path.join(out, 'formula_baseline.csv'), index=False)
        print(f'\n3. FORMULA vs COVERAGE-ONLY STEP ({npts} points; step height = observed full-coverage admission)')
        print(B.round(3).to_string(index=False))
    if 4 in run:
        V = check_voters()
        V.to_csv(os.path.join(out, 'voters.csv'), index=False)
        print('\n4. SIMULATED VOTERS by number of voters')
        print(V.round(3).to_string(index=False))
    if 5 in run:
        CF, CS = check_copeland(datasets)
        CF.to_csv(os.path.join(out, 'copeland_full_zoo.csv'), index=False)
        CS.to_csv(os.path.join(out, 'copeland_subzoo.csv'), index=False)
        print('\n5. COPELAND: full-zoo admission (with mean and median rank for reference)')
        print(CF.round(3).to_string(index=False))
        print('\n   Sub-zoos: admission by coverage (mean over sub-zoos)')
        print(CS[CS.coverage.isin([0.5, 0.6, 0.667, 0.75, 1.0])]
              .pivot_table(index=['dataset', 'config'], columns='coverage', values='copeland').round(3).to_string())
    if 6 in run:
        A = check_accuracy(datasets)
        A.to_csv(os.path.join(out, 'synthetic_cindex.csv'), index=False)
        print('\n6. SYNTHETIC TEST C-INDEX (seed ensemble, iid test)')
        print(A.pivot_table(index=['dataset', 'model'], columns='world', values='cindex')
              [[w for w, _, _ in ACC_WORLDS]].round(3).to_string())
    if 7 in run:
        T = check_ties(datasets)
        T.to_csv(os.path.join(out, 'tie_breaking.csv'), index=False)
        T['diff'] = T.shared - T.by_order
        A = T.groupby(['dataset', 'config', 'rule', 'coverage'])[['by_order', 'shared']].mean()
        A['diff'] = A.shared - A.by_order
        print('\n7. TIE-BREAKING: admission with tied places shared minus admission with ties broken by group order')
        print('   full zoo, max:', T[T.full].groupby('rule')['diff'].max().round(4).to_dict(),
              '| min:', T[T.full].groupby('rule')['diff'].min().round(4).to_dict())
        print('   coverage averages, max:', A.groupby('rule')['diff'].max().round(4).to_dict(),
              '| min:', A.groupby('rule')['diff'].min().round(4).to_dict())
        lo = A.reset_index()
        lo = lo[lo.config.str.contains('temporal|gap') & (lo.coverage <= 0.5)]
        print('   temporal shortcut and gap driver at coverage <= 1/2, max shared admission:',
              lo.groupby('rule').shared.max().round(4).to_dict())


def displacement_and_matched(datasets, out):
    """Checks 1 and 2: compute, save and print."""
    DF, DS, MT, RD = check_displacement_and_matched(datasets)
    for name, df in (('displacement_full_zoo', DF), ('displacement_subzoo_temporal', DS),
                     ('matched_subzoo', MT), ('matched_rank_distribution', RD)):
        df.to_csv(os.path.join(out, f'{name}.csv'), index=False)

    print('\n1. DISPLACEMENT, full zoo: admitted / driver displaced (share of samples)')
    t = DF.assign(v=DF.admitted.round(3).astype(str) + ' / ' + DF.driver_displaced.round(3).astype(str))
    print(t.pivot_table(index=['dataset', 'config', 'coverage'], columns='rule', values='v', aggfunc='first')[RANKED]
          .to_string())
    print('\n   Share of admissions that displace a driver (all full-zoo configurations, admitted > 1%)')
    a = DF[DF.admitted > 0.01]
    print((a.groupby(['dataset', 'rule']).driver_displaced.sum() / a.groupby(['dataset', 'rule']).admitted.sum())
          .unstack('rule')[RANKED].round(2).to_string())
    print('\n   Temporal sub-zoos, mean rank: admitted / driver displaced by coverage (mean over strengths, sub-zoos)')
    s = DS[DS.rule == 'mean rank'].groupby(['dataset', 'coverage'])[['admitted', 'driver_displaced']].mean()
    print(s.unstack('dataset').round(3).to_string())

    print('\n2. MATCHED: gap driver vs temporal shortcut, admission by coverage (mean over sub-zoos)')
    keep = [0.5, 0.6, 0.667, 0.75, 1.0]
    m = MT[MT.coverage.isin(keep)].pivot_table(index=['dataset', 'rule'], columns=['coverage', 'feature'],
                                               values='admitted')
    print(m.reindex(RULES6, level='rule').round(3).to_string())
    print('\n   Readers\' mean rank of the carrier group, per sample')
    print(RD.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
