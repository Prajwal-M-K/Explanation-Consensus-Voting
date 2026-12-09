"""A TRUE driver that only the sequence models can read: the missing cell of the
truth x readability table.

The temporal shortcut lives in the step gaps, which only the sequence members see, and the consensus
keeps it out while half of the zoo reads it. This script plants a true driver in exactly that channel
(synth.PlantedTruth(gap_weight=w); see the synth.py docstring): every sample gets a latent g ~ N(0, 1),
its gaps are stretched by exp(0.5 g) as the shortcut stretches them, and w * g is added to the risk
index. The gaps group therefore holds a true driver instead of a shortcut, with the same contents, the
same distribution and the same possible readers. Only the causal role differs.

The weight sets how strongly the readers rely on the driver. A driver cannot match the shortcut's own
strength measure (correlation with the early-event score): the shortcut is built from the realised
outcome, luck included, while a driver only enters the risk index, so the outcome noise caps its
correlation at 0.62 (ADNI), 0.28 (sepsis) and 0.54 (drought), below the strong shortcut's 0.9. What sets
admission is the readers' standing u (the voting formula: R = c u + (1 - c) n). Non-readers cannot see the
gaps, so n is the shortcut's by construction, and the weight is chosen so that the readers rank the
driver near the top, as the shortcut's users do (u = 0.86-0.99 on sepsis and drought). w = 2 makes the
gap driver the largest single term of the risk index (each other driver has weight 1). The analyze
stage reports the measured u next to the shortcut's.

Stages (run from the repository root):
  check    seconds-to-minutes, CPU. Verifies that the main benchmark world is unchanged (its outcomes
           equal the stored clean runs'), then prints the gap world: oracle C-index, event rate,
           correlation of g with the risk index and with the early-event score, and checks that the
           shifted test changes only the gaps.
  train    the long step. Trains the zoo (5 seeds each) on the gap world, stored under
           <runs>/gapdriver/gap_w<w>/ like a benchmark configuration, with the attributions and the
           iid / shifted test scores. Resumable. Sequence members want a GPU; static members run on CPU.
           --models / --seeds select a chunk, so the two kinds can run on different machines.
  analyze  minutes, CPU, no training. With every run present: the usage test (iid vs shifted test,
           paired bootstrap, as for the shortcuts), the driver's admission to the consensus top 4 under
           the five rules in the full zoo and in every sub-zoo of at least three members (by readers'
           coverage), the formula quantities u, n, d and c*, and the temporal shortcut's numbers next
           to them. With only some runs (a pilot), a per-run report instead.

    python scripts/gap_driver.py --cohort sepsis --stages check
    python scripts/gap_driver.py --cohort sepsis --stages train --models mamba --seeds 0   # pilot run
    python scripts/gap_driver.py --cohort sepsis --stages analyze                           # pilot report
    python scripts/gap_driver.py --cohort sepsis --stages train analyze                     # everything
The analyze stage reads results/aggregator_check and results/rank_decomposition (if present) for the
temporal shortcut's numbers.
Outputs: <runs>/gapdriver/ (runs), <runs>/analysis/gapdriver/ (usage.csv, full_zoo.csv, subzoo.csv,
formula.csv, summary.json, summary.txt)
"""
import argparse
import json
import os
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

from consensus_bench.analysis import shortcut_usage_test
from consensus_bench.attribution import rank_normalize, seed_mean
from consensus_bench.data.registry import COHORTS
from consensus_bench.design import CACHE_DIR, RESULTS_ROOT, RUNS_ROOT, ZOO_ORDER
from consensus_bench.experiments import load_attr, run_sweep
from consensus_bench.pipeline import pipeline_for
from consensus_bench.synth import CARRIER_GROUP, PlantedTruth, outcome_signal
from consensus_bench.voting import AGGS, K, admission

GAP_WEIGHT = 2.0
STAGE = 'gapdriver'
GROUP = CARRIER_GROUP['temporal']                   # the gaps group: shortcut carrier in the main world
RULES = [a for a in AGGS if a != 'lineage mean']


def same_outcomes(ev_a, tm_a, ev_b, tm_b):
    """Events equal and times equal up to floating-point noise (runs made on different machines differ
    by ~1e-14 days)."""
    return np.array_equal(ev_a, ev_b) and np.allclose(tm_a, tm_b, rtol=0, atol=1e-6)


def check_outcomes(p, cid, present):
    """Every run of the gap world was trained and scored on the same outcomes."""
    ref, bad = None, []
    for m, s in present:
        _, arr = p.store.load(STAGE, cid, m, s)
        cur = (arr['event_test_iid'], arr['time_test_iid'])
        if ref is None:
            ref = cur
        elif not same_outcomes(*cur, *ref):
            bad.append(f'{m}_s{s}')
    if bad:
        sys.exit(f'{len(bad)} gap-world runs were scored on different outcomes than the rest ({bad[:5]}); '
                 'they cannot be analysed together.')


def gap_world(p, w):
    return PlantedTruth(p.splits(p.main_config), p.groups(p.main_config),
                        signal=p.calibration()['signal'], gap_weight=w)


# ---------------------------------------------------------------------------
def stage_check(p, w, zoo, log):
    sig = p.calibration()['signal']
    main = PlantedTruth(p.splits(p.main_config), p.groups(p.main_config), signal=sig)
    ref = next(((m, s) for m in zoo for s in p.bench_seeds if p.store.exists('benchmark', 'clean', m, s)), None)
    if ref is None:
        log('  main world: no stored clean run to compare with (skipped)')
    else:
        _, arr = p.store.load('benchmark', 'clean', *ref)
        ev, _, tm = main.outcomes['test']
        same = same_outcomes(arr['event_test_iid'], arr['time_test_iid'], ev, tm)
        log(f'  main world unchanged (outcomes equal the stored benchmark/clean/{ref[0]}_s{ref[1]}): {same}')
        if not same:
            sys.exit('The main benchmark world changed; do not train.')
    pt = gap_world(p, w)
    rep, rep0 = pt.sanity(), main.sanity()
    log(f'  gap world {pt.world}: signal {sig:.3f}, driver weights {pt.weights}')
    log(f'  driver groups {pt.driver_groups}')
    for sp in ('train', 'val', 'test'):
        g, eta = pt.gap[sp], pt.eta[sp]
        z = outcome_signal(pt.base(sp))
        log(f'  {sp:5s} oracle C {rep[sp]["oracle_c"]:.3f} (main {rep0[sp]["oracle_c"]:.3f}) | '
            f'event rate {rep[sp]["event_rate"]:.3f} | corr(g, risk index) {np.corrcoef(g, eta)[0, 1]:.3f} | '
            f'corr(g, early-event score) {np.corrcoef(g, z)[0, 1]:.3f}')
    b = pt.make('clean', 'none')
    iid, sh = b['test_iid'], b['test_shift']
    same_static = np.array_equal(iid.static_features(), sh.static_features())
    same_node = np.array_equal(iid.node, sh.node) and np.array_equal(iid.glob, sh.glob)
    real = (np.arange(iid.delta_t.shape[1])[None, :] < iid.vlen[:, None]) & (iid.delta_t > 0)
    gaps_moved = float(np.mean(~np.isclose(iid.delta_t[real], sh.delta_t[real])))
    log(f'  shifted test: inputs other than the gaps unchanged {same_static and same_node}; '
        f'share of real gaps redrawn {gaps_moved:.3f}; outcomes unchanged '
        f'{np.array_equal(iid.event, sh.event) and np.array_equal(iid.time, sh.time)}')
    log(f'  carrier-outcome correlation by split: {b["meta"]["carrier_outcome_corr"]}')


def stage_train(p, w, zoo, models, seeds, log):
    pt = gap_world(p, w)
    b = pt.make('clean', 'none')
    log(f'  training {models} x seeds {seeds} on {pt.world} ({p.device})')
    run_sweep(p.store, STAGE, pt.world, models, seeds, b['train'], b['val'],
              {'test_iid': b['test_iid'], 'test_shift': b['test_shift']}, groups=pt.groups,
              attr_split='test_iid', device=p.device, model_kw=p.model_kw)
    os.makedirs(os.path.join(p.runs, STAGE, pt.world), exist_ok=True)
    with open(os.path.join(p.runs, STAGE, pt.world, 'world.json'), 'w') as f:
        json.dump({**b['meta'], 'driver_groups': pt.driver_groups, 'sanity': pt.sanity()}, f, indent=1,
                  default=float)


# ---------------------------------------------------------------------------
def pilot_report(p, cid, present, log, results):
    rows = []
    for m, s in present:
        rec, arr = p.store.load(STAGE, cid, m, s)
        j = rec['groups'].index(GROUP)
        u = rank_normalize(np.abs(arr['attr']))[:, j]
        rows.append({'model': m, 'seed': s, 'C_iid': rec['cindex_test_iid'], 'C_shift': rec['cindex_test_shift'],
                     'drop': rec['cindex_test_iid'] - rec['cindex_test_shift'],
                     'gap_group_standing': float(u.mean()), 'share_standing_ge_0.9': float((u >= 0.9).mean())})
    log('  pilot (not every run is present; no consensus yet):')
    log(pd.DataFrame(rows).round(4).to_string(index=False))
    log('  The shortcut users\' standing u to compare with: '
        f"{os.path.join(results, 'rank_decomposition', 'params.csv')} (temporal_*, column u).")


def stage_analyze(p, w, zoo, n_boot, log, results):
    cid = f'gap_w{w:g}'
    seeds = p.bench_seeds
    present = [(m, s) for m in zoo for s in seeds if p.store.exists(STAGE, cid, m, s)]
    if not present:
        log(f'  no runs under {os.path.join(p.runs, STAGE, cid)} yet: run the train stage first.')
        return
    if len(present) < len(zoo) * len(seeds):
        pilot_report(p, cid, present, log, results)
        return
    check_outcomes(p, cid, present)
    out = os.path.join(p.out, STAGE)
    os.makedirs(out, exist_ok=True)

    U = shortcut_usage_test(p.store, STAGE, [cid], zoo, seeds, n_boot=n_boot)
    U.to_csv(os.path.join(out, 'usage.csv'), index=False)
    readers = [m for m in zoo if m in set(U[U.uses].model)]
    log('  usage test (C-index drop when the gaps are redrawn):')
    log(U[['model', 'drop', 'ci_lo', 'ci_hi', 'p', 'uses']].round(4).to_string(index=False))
    log(f'  readers: {readers} ({len(readers)}/{len(zoo)})')

    a = load_attr(p.store, STAGE, cid, zoo, seeds)
    names = a['_groups']
    j = names.index(GROUP)
    imps = {m: np.abs(seed_mean(a[m])) for m in zoo}
    ranks = {m: rank_normalize(v) for m, v in imps.items()}
    world = json.load(open(os.path.join(p.runs, STAGE, cid, 'world.json')))

    # full zoo: the gap driver and every other driver group, five rules
    F = []
    for drv, gs in world['driver_groups'].items():
        for g in gs:
            for agg in AGGS:
                F.append({'driver': drv, 'group': g, 'aggregator': agg,
                          'in_top_k': admission(agg, imps, ranks, zoo, names.index(g))})
    F = pd.DataFrame(F)
    F.to_csv(os.path.join(out, 'full_zoo.csv'), index=False)

    # sub-zoos by readers' coverage
    S = []
    for size in range(3, len(zoo) + 1):
        for sub in combinations(zoo, size):
            cov = round(sum(m in readers for m in sub) / size, 3)
            for agg in RULES:
                S.append({'members': ' '.join(sub), 'size': size, 'coverage': cov, 'aggregator': agg,
                          'in_top_k': admission(agg, imps, ranks, list(sub), j)})
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(out, 'subzoo.csv'), index=False)

    # formula, within this configuration (exact): R = c u + (1 - c) n against d
    cons = np.mean([ranks[m] for m in zoo], axis=0)
    d = -np.sort(-np.delete(cons, j, axis=1), axis=1)[:, K - 1]
    non = [m for m in zoo if m not in readers]
    n = np.mean([ranks[m][:, j] for m in non], axis=0) if non else np.zeros(len(d))
    u = np.mean([ranks[m][:, j] for m in readers], axis=0) if readers else np.zeros(len(d))
    with np.errstate(divide='ignore', invalid='ignore'):
        cstar = np.where(u > n, (d - n) / (u - n), np.inf)
    Fm = []
    for c, o in S[S.aggregator == 'mean rank'].groupby('coverage').in_top_k.mean().items():
        Fm.append({'coverage': c, 'observed': o, 'predicted': float((c > cstar).mean())})
    Fm = pd.DataFrame(Fm)
    Fm.to_csv(os.path.join(out, 'formula.csv'), index=False)

    # the temporal shortcut on the same cohort, for comparison
    cmp_rows = []
    fz = os.path.join(results, 'aggregator_check', 'full_zoo.csv')
    sz = os.path.join(results, 'aggregator_check', 'subzoo_temporal.csv')
    pr = os.path.join(results, 'rank_decomposition', 'params.csv')
    A = pd.read_csv(fz) if os.path.exists(fz) else None
    B = pd.read_csv(sz) if os.path.exists(sz) else None
    P = pd.read_csv(pr) if os.path.exists(pr) else None
    for st in ('weak', 'medium', 'strong'):
        sc = f'temporal_{st}'
        row = {'feature': f'temporal shortcut, {st}'}
        if A is not None:
            r = A[(A.dataset == p.cohort) & (A.config == sc)]
            row['users'] = r.coverage.iloc[0] if len(r) else ''
            row.update({f'full zoo, {agg}': v for agg, v in r.set_index('aggregator').admitted.items()
                        if agg in RULES})
        if B is not None:
            r = B[(B.dataset == p.cohort) & (B.config == sc) & (B.aggregator == 'mean rank')]
            row.update({f'sub-zoos at {c:g}, mean rank': v for c, v in r.groupby('coverage').admitted.mean().items()
                        if round(c, 3) in (0.5, 0.75)})
        if P is not None:
            r = P[(P.dataset == p.cohort) & (P.config == sc)]
            if len(r):
                row.update({'u': r.u.iloc[0], 'n': r.n.iloc[0], 'd': r.d.iloc[0], 'median c*': r.median_cstar.iloc[0]})
        cmp_rows.append(row)
    g_row = {'feature': f'gap driver (true), w = {w:g}', 'users': f'{len(readers)}/{len(zoo)}',
             **{f'full zoo, {agg}': F[(F.driver == "gap") & (F.aggregator == agg)].in_top_k.iloc[0] for agg in RULES},
             **{f'sub-zoos at {c:g}, mean rank': v for c, v in
                S[S.aggregator == 'mean rank'].groupby('coverage').in_top_k.mean().items() if round(c, 3) in (0.5, 0.75)},
             'u': float(u.mean()), 'n': float(n.mean()), 'd': float(d.mean()),
             'median c*': float(np.median(cstar))}
    C = pd.DataFrame([g_row] + cmp_rows)

    lines = [f'{p.cohort}: gap driver, w = {w:g}; readers {readers}',
             '', 'Full zoo, share of samples in the consensus top 4 (every driver group in the gap world):',
             F.pivot_table(index=['driver', 'group'], columns='aggregator', values='in_top_k', sort=False)[RULES]
             .round(3).to_string(),
             '', "Sub-zoos: gap driver in the top 4 by the readers' coverage (mean over sub-zoos):",
             S.pivot_table(index='coverage', columns='aggregator', values='in_top_k')[RULES].round(3).to_string(),
             '', 'Formula (mean rank, within this configuration): predicted vs observed sub-zoo admission',
             Fm.round(3).to_string(index=False),
             '', 'Gap driver against the temporal shortcut on the same cohort:',
             C.round(3).to_string(index=False)]
    txt = '\n'.join(lines)
    log(txt)
    open(os.path.join(out, 'summary.txt'), 'w', encoding='utf-8').write(txt + '\n')
    json.dump({'cohort': p.cohort, 'world': cid, 'gap_weight': w, 'zoo': zoo, 'readers': readers,
               'u': float(u.mean()), 'n': float(n.mean()), 'd': float(d.mean()), 'median_cstar': float(np.median(cstar)),
               'sanity': world.get('sanity')},
              open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=float)
    log(f'  written to {out}')


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cohort', required=True, choices=COHORTS)
    ap.add_argument('--stages', nargs='+', default=['check'], choices=['check', 'train', 'analyze'])
    ap.add_argument('--weight', type=float, default=GAP_WEIGHT, help=f'gap-driver weight (default {GAP_WEIGHT:g})')
    ap.add_argument('--models', nargs='+', default=None, help='train only these members (one chunk)')
    ap.add_argument('--seeds', type=int, nargs='+', default=None, help='train only these seeds (one chunk)')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--cache', default=CACHE_DIR, help='folder with the prepared arrays')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder of the result tables (read: aggregator_check, '
                    'rank_decomposition)')
    a = ap.parse_args()
    p = pipeline_for(a.cohort, runs_root=a.runs_root, cache=a.cache)
    zoo = [m for m in ZOO_ORDER if m in p.bench_zoo()]
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    pd.set_option('display.width', 220)
    for st in ('check', 'train', 'analyze'):
        if st not in a.stages:
            continue
        log(f'\n===== {a.cohort}: gap driver, stage {st} =====')
        if st == 'check':
            stage_check(p, a.weight, zoo, log)
        elif st == 'train':
            models = [m for m in zoo if a.models is None or m in a.models]
            seeds = [s for s in p.bench_seeds if a.seeds is None or s in a.seeds]
            if a.models and set(a.models) - set(zoo):
                log(f'  not in the zoo, skipped: {sorted(set(a.models) - set(zoo))}')
            stage_train(p, a.weight, zoo, models, seeds, log)
        else:
            stage_analyze(p, a.weight, zoo, a.n_boot, log, a.results)
    log(f'Done in {time.time() - t0:.0f} s.')


if __name__ == '__main__':
    main()
