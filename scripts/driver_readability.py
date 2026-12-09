"""Truth against readability on the real models: which members read each TRUE
driver, and does the consensus follow the readers?

The shortcut analysis measures who uses a shortcut with a decorrelated test split. This script does the
same for the three planted drivers, on the CLEAN benchmark configuration:

  usage      For each driver, a test split identical to the clean iid test except that the driver's
             information is redrawn independently of the outcome (the outcome itself is unchanged):
               static       the driver input is replaced by another sample's value (a global column is
                            permuted; a unit feature has its whole trajectory shifted to another
                            sample's index-step level, so its shape is kept);
               interaction  both inputs are moved together, with one permutation, in the same way;
               temporal     the index-step level is kept and the last two increments of the trajectory
                            are replaced by another sample's (steps before them move by the same
                            offset), so only the curvature changes. Static members, which see only
                            the index step, are unaffected by construction.
             A member READS a driver if its seed-ensemble C-index is significantly lower on that split
             (patient-clustered paired bootstrap, p < 0.05 and drop > 0.002, as for shortcuts).
             Sequence members predict from their saved weights. Static members were not saved, so
             they are refitted on the clean configuration with the stored settings and seeds; the
             refit's iid-test hazards are compared with the stored ones (a refit need not equal the
             stored fit exactly when a library version has changed).
  consensus  From the stored clean attributions: the rate at which each driver group is in the
             consensus top k under the five voting rules, in the full zoo and in every sub-zoo of at
             least three members, against the share of the sub-zoo that reads the driver. Prints the
             truth x readability table next to the strong universal and temporal shortcuts.
  --near-copies  Also redraw, with the same permutation, every input that carries a driver's information:
             a column of the static view with |r| > 0.8 against a level driver input, or a unit trajectory
             whose last-three-step curvature has |r| > 0.8 against the temporal driver's (both found on
             the training split). Without it, a near-copy left in place (on ADNI, a p-tau score that
             correlates 1.00 with the driver input) keeps the information and hides the driver's use.
             Results go to <runs>/analysis/nearcopy/ so they do not overwrite the plain redraw.

Run from the repository root (CPU). The work is split into chunks. The fit stage predicts the redrawn
tests for the chosen (model, seed) runs and caches each one, so chunks can run on different days and an
interrupted chunk resumes. Sequence members only predict (minutes); RSF, XGBoost and the additive model
are refitted, and RSF is the heavy one (--n-jobs caps its cores). usage and consensus fit nothing.
    python scripts/driver_readability.py --cohort sepsis --check                       # invariants, seconds
    python scripts/driver_readability.py --cohort sepsis --stages fit --models mamba transformer neural_ode xgb additive
    python scripts/driver_readability.py --cohort sepsis --stages fit --models rsf --seeds 0 42
    python scripts/driver_readability.py --cohort sepsis --stages usage consensus       # combine, minutes
    python scripts/driver_readability.py --cohort adni --near-copies --check            # near-copy redraw
usage uses every cached seed of each member (at least one each).
Outputs: <runs>/analysis/driver_hazards/*.npz, driver_usage.csv, driver_usage_refit.csv, driver_usage.json,
driver_consensus.csv, driver_subzoo.csv
"""
import argparse
import json
import os
import time
from itertools import combinations

import numpy as np
import pandas as pd

from consensus_bench.attribution import rank_normalize, seed_mean
from consensus_bench.data.registry import COHORTS
from consensus_bench.design import CACHE_DIR, RESULTS_ROOT, RUNS_ROOT, ZOO_ORDER
from consensus_bench.experiments import DEEP_MODELS, load_attr
from consensus_bench.models.zoo import evaluate_hazards, make_model, seed_ensemble
from consensus_bench.pipeline import pipeline_for
from consensus_bench.survival import paired_bootstrap_cindex
from consensus_bench.synth import raw_driver_terms, ref_value
from consensus_bench.voting import AGGS, K, admission

DRIVERS = ('static', 'interaction', 'temporal')
ALPHA, MIN_DROP = 0.05, 0.002
NEAR_COPY_R = 0.8                                   # as for the proxy-aware answer key
SHORTCUT_CFGS = ('universal_strong', 'temporal_strong')


# ---------------------------------------------------------------------------
# Redrawn test splits
# ---------------------------------------------------------------------------
def _level_redraw(d, ref, perm):
    """Give every sample the driver input of sample perm[i]. Global column: permute it. Unit feature:
    shift the whole real trajectory so its index-step value becomes sample perm[i]'s (shape kept)."""
    if ref[0] == 'glob':
        j = d.global_index(ref[1])
        d.glob[:, j] = d.glob[perm, j]
        return
    rows = np.arange(len(d))
    T = d.node.shape[2]
    real = np.arange(T)[None, :] < d.vlen[:, None]                          # [N, T]
    for u in ref[1]:
        last = d.node[rows, u, d.vlen - 1, ref[2]].astype(float)
        off = (last[perm] - last)[:, None]
        d.node[:, u, :, ref[2]] = np.where(real, d.node[:, u, :, ref[2]] + off, d.node[:, u, :, ref[2]])


def _shape_redraw(d, ref, perm, ok):
    """Keep the index-step level; give sample i the last two increments of sample perm[i] (both with at
    least three real steps); steps before the last three move with the third-last step."""
    rows = np.where(ok)[0]
    L = d.vlen[rows]
    T = d.node.shape[2]
    for u in ref[1]:
        x = d.node[rows, u, :, ref[2]].astype(float)                        # [n, T]
        r = np.arange(len(rows))
        x1, x2, x3 = x[r, L - 1], x[r, L - 2], x[r, L - 3]
        d1, d2 = x1 - x2, x2 - x3                                            # last two increments
        nx2 = x1 - d1[perm]
        nx3 = nx2 - d2[perm]
        new = x.copy()
        new[r, L - 2] = nx2
        new[r, L - 3] = nx3
        before = np.arange(T)[None, :] < (L - 3)[:, None]
        new = np.where(before, x + (nx3 - x3)[:, None], new)
        d.node[rows, u, :, ref[2]] = new.astype(d.node.dtype)


def _curvature(x, L):
    """[n, T] trajectories, [n] real lengths (>= 3) -> change of the last increment."""
    r = np.arange(len(L))
    return (x[r, L - 1] - x[r, L - 2]) - (x[r, L - 2] - x[r, L - 3])


def _abs_corr(v, X):
    """|Pearson r| of v [n] with every column of X [n, k]; constant columns get 0."""
    v = (v - v.mean()) / (v.std() + 1e-12)
    sd = X.std(0)
    r = np.abs(((X - X.mean(0)) / np.where(sd > 1e-12, sd, 1.0)).T @ v) / len(v)
    r[sd <= 1e-12] = 0.0
    return r


def _static_columns(d):
    """A ref for every column of d.static_features(), in its order: index-step unit features, then globals."""
    U, F = d.node.shape[1], d.node.shape[3]
    return [('node', (u,), f) for u in range(U) for f in range(F)] + [('glob', g) for g in d.global_names]


def _own_columns(ref):
    return {ref} if ref[0] == 'glob' else {('node', (u,), ref[2]) for u in ref[1]}


def ref_name(d, ref):
    if ref[0] == 'glob':
        return ref[1]
    return '+'.join(f'{d.layout.unit_names[u]}:{d.layout.feature_names[ref[2]]}' for u in ref[1])


def _unit_curvatures(d, ok):
    """{(u, f): curvature [n]} for every non-constant unit trajectory, over the samples in `ok`."""
    L = d.vlen[ok]
    out = {}
    for u in range(d.node.shape[1]):
        for f in range(d.node.shape[3]):
            c = _curvature(d.node[ok, u, :, f].astype(float), L)
            if c.std() > 1e-12:
                out[(u, f)] = c
    return out


def _driver_curvature(d, spec, ok):
    units, feat = list(spec.temporal[1]), spec.temporal[2]
    return _curvature(d.node[ok][:, units][..., feat].mean(axis=1).astype(float), d.vlen[ok])


def near_copies(train, spec, thr=NEAR_COPY_R):
    """{driver: [(ref, |r|), ...]}: inputs other than the driver's own that carry its information, found on
    the training split. Level drivers: columns of the static view with |r| > thr against a driver input.
    Temporal driver: unit trajectories whose last-three-step curvature has |r| > thr against the driver's."""
    cols = _static_columns(train)
    X = train.static_features().astype(float)
    out = {}
    for drv, refs in (('static', [spec.static]), ('interaction', list(spec.interaction))):
        own = set().union(*(_own_columns(r) for r in refs))
        hits = {}
        for ref in refs:
            r = _abs_corr(ref_value(train, ref), X)
            for j in np.where(r > thr)[0]:
                if cols[j] not in own:
                    hits[cols[j]] = max(hits.get(cols[j], 0.0), float(r[j]))
        out[drv] = sorted(hits.items(), key=lambda kv: -kv[1])
    ok = train.vlen >= 3
    drv_c = _driver_curvature(train, spec, ok)
    own = _own_columns(spec.temporal)
    hits = {}
    for (u, f), c in _unit_curvatures(train, ok).items():
        ref = ('node', (u,), f)
        r = abs(float(np.corrcoef(c, drv_c)[0, 1]))
        if ref not in own and r > thr:
            hits[ref] = r
    out['temporal'] = sorted(hits.items(), key=lambda kv: -kv[1])
    return out


def redrawn_tests(test, spec, seed=0, extra=None):
    """{driver: SurvData} -- the clean iid test with one driver's information redrawn. `extra` (from
    near_copies) adds inputs that are redrawn with the driver's permutation. The permutations are drawn in
    the same order either way, so without `extra` the splits are those of the plain redraw."""
    extra = extra or {}
    rng = np.random.default_rng(7_000 + seed)
    out = {}
    d = test.copy()
    perm = rng.permutation(len(test))
    for ref in [spec.static] + [r for r, _ in extra.get('static', [])]:
        _level_redraw(d, ref, perm)
    out['static'] = d
    d = test.copy()
    perm = rng.permutation(len(test))
    for ref in list(spec.interaction) + [r for r, _ in extra.get('interaction', [])]:
        _level_redraw(d, ref, perm)
    out['interaction'] = d
    d = test.copy()
    ok = test.vlen >= 3
    perm = rng.permutation(int(ok.sum()))
    for ref in [spec.temporal] + [r for r, _ in extra.get('temporal', [])]:
        _shape_redraw(d, ref, perm, ok)
    out['temporal'] = d
    return out


def residual_information(test, tests, spec):
    """Largest |r| left between a driver's original information and any input of its redrawn split: the
    static view against the level driver inputs, unit curvatures against the temporal driver's curvature.
    A value near 1 means a near-copy still carries the driver."""
    cols = _static_columns(test)
    rows = []
    for drv, refs in (('static', [spec.static]), ('interaction', list(spec.interaction))):
        X = tests[drv].static_features().astype(float)
        best, where = 0.0, ''
        for ref in refs:
            r = _abs_corr(ref_value(test, ref), X)
            j = int(np.argmax(r))
            if r[j] > best:
                best, where = float(r[j]), ref_name(test, cols[j])
        rows.append({'driver': drv, 'max_abs_r_left': best, 'carried_by': where})
    ok = test.vlen >= 3
    drv_c = _driver_curvature(test, spec, ok)
    best, where = 0.0, ''
    for (u, f), c in _unit_curvatures(tests['temporal'], ok).items():
        r = abs(float(np.corrcoef(c, drv_c)[0, 1]))
        if r > best:
            best, where = r, ref_name(test, ('node', (u,), f))
    rows.append({'driver': 'temporal', 'max_abs_r_left': best, 'carried_by': where})
    return pd.DataFrame(rows)


def check_redraws(test, tests, spec, eta):
    """Invariants: each redraw changes its own driver term, leaves the other two unchanged, breaks the
    term's correlation with the risk index, and (temporal) leaves the static view unchanged."""
    base = raw_driver_terms(test, spec)
    ok = base['_temporal_ok']
    rows = []
    for drv, d in tests.items():
        t = raw_driver_terms(d, spec)
        row = {'redrawn': drv}
        for k in DRIVERS:
            a, b = (base[k][ok], t[k][ok]) if k == 'temporal' else (base[k], t[k])
            row[f'{k}_changed'] = float(np.mean(~np.isclose(a, b)))
            row[f'{k}_corr_eta'] = float(np.corrcoef(b, (eta[ok] if k == 'temporal' else eta))[0, 1])
        row['static_view_changed'] = float(np.mean(~np.isclose(test.static_features(), d.static_features())))
        rows.append(row)
    base_row = {'redrawn': '(none)'}
    for k in DRIVERS:
        base_row[f'{k}_corr_eta'] = float(np.corrcoef(base[k][ok] if k == 'temporal' else base[k],
                                                       eta[ok] if k == 'temporal' else eta)[0, 1])
    return pd.DataFrame([base_row] + rows)


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
def fit_members(p, jobs, b, tests, cache, n_jobs, log):
    """Predict the iid and redrawn tests for each (model, seed) in `jobs` and cache the result in
    cache/<model>_s<seed>.npz. A cached pair is skipped, so an interrupted chunk resumes."""
    os.makedirs(cache, exist_ok=True)
    splits = {'iid': b['test_iid'], **tests}
    for m, s in jobs:
        f = os.path.join(cache, f'{m}_s{s}.npz')
        if os.path.exists(f):
            log(f'    {m:11s} s{s:<4d} cached')
            continue
        t0 = time.time()
        _, arr = p.store.load('benchmark', 'clean', m, s)
        if m in DEEP_MODELS:
            net = p.store.load_model('benchmark', 'clean', m, s, device=p.device)
        else:
            kw = dict((p.model_kw or {}).get(m) or {})
            if m == 'rsf' and n_jobs:
                kw['n_jobs'] = n_jobs
            net = make_model(m, device=p.device, **kw)
            net.fit(b['train'], b['val'], seed=s)
        hz = {sp: net.predict_hazards(d) for sp, d in splits.items()}
        diff = float(np.abs(hz['iid'] - arr['hazards_test_iid']).max())
        secs = time.time() - t0
        np.savez_compressed(f, **hz, max_abs_diff_vs_stored=diff, secs=secs)
        log(f'    {m:11s} s{s:<4d} {"loaded" if m in DEEP_MODELS else "refit "} '
            f'(iid hazards vs stored: max |diff| {diff:.2e}; {secs:.0f}s)')
        del net


def load_cached(cache, zoo):
    """{model: {split: [S, N, bins]}} from every cached seed, the per-run log, and the members with none."""
    out, rows, missing = {}, [], []
    for m in zoo:
        files = sorted(f for f in os.listdir(cache) if f.startswith(f'{m}_s') and f.endswith('.npz')) \
            if os.path.isdir(cache) else []
        if not files:
            missing.append(m)
            continue
        out[m] = {}
        for f in files:
            z = np.load(os.path.join(cache, f))
            for sp in ('iid',) + DRIVERS:
                out[m].setdefault(sp, []).append(z[sp])
            rows.append({'model': m, 'seed': int(f[len(m) + 2:-4]),
                         'max_abs_diff_vs_stored': float(z['max_abs_diff_vs_stored']), 'secs': float(z['secs'])})
    return out, pd.DataFrame(rows), missing


def usage_table(hz, test, n_boot):
    rows = []
    for m, by in hz.items():
        evs = {sp: seed_ensemble([evaluate_hazards(h, test) for h in hs]) for sp, hs in by.items()}
        for drv in DRIVERS:
            iid, red = evs['iid'], evs[drv]
            if np.allclose(iid['risk'], red['risk']):
                rows.append({'driver': drv, 'model': m, 'cindex_iid': iid['cindex'], 'cindex_redrawn': red['cindex'],
                             'drop': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.0, 'p': 1.0, 'reads': False})
                continue
            pb = paired_bootstrap_cindex(iid, red, n_boot=n_boot, alternative='greater')
            rows.append({'driver': drv, 'model': m, 'cindex_iid': iid['cindex'], 'cindex_redrawn': red['cindex'],
                         'drop': pb['obs_diff'], 'ci_lo': pb['ci95'][0], 'ci_hi': pb['ci95'][1],
                         'p': pb['p_value'], 'reads': bool(pb['p_value'] < ALPHA and pb['obs_diff'] > MIN_DROP)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Consensus
# ---------------------------------------------------------------------------
def consensus_tables(p, zoo, info, usage):
    a = load_attr(p.store, 'benchmark', 'clean', zoo, p.bench_seeds)
    names = a['_groups']
    imps = {m: np.abs(seed_mean(a[m])) for m in zoo}
    ranks = {m: rank_normalize(v) for m, v in imps.items()}
    full, sub = [], []
    for drv in DRIVERS:
        readers = set(usage[(usage.driver == drv) & usage.reads].model)
        for g in info['driver_groups'][drv]:
            j = names.index(g)
            for agg in AGGS:
                full.append({'driver': drv, 'group': g, 'aggregator': agg,
                             'readers': f'{len(readers & set(zoo))}/{len(zoo)}',
                             'reader_models': ' '.join(m for m in zoo if m in readers),
                             'in_top_k': admission(agg, imps, ranks, zoo, j)})
                if agg == 'lineage mean':
                    continue
                for size in range(3, len(zoo) + 1):
                    for s in combinations(zoo, size):
                        sub.append({'driver': drv, 'group': g, 'aggregator': agg,
                                    'coverage': round(sum(m in readers for m in s) / size, 3),
                                    'in_top_k': admission(agg, imps, ranks, list(s), j)})
    return pd.DataFrame(full), pd.DataFrame(sub)


def truth_by_readability(p, cohort, F, gates_out, results):
    """Drivers (true) next to the strong universal / temporal shortcuts (false), full zoo."""
    rows = []
    for drv, t in F.groupby('driver', sort=False):
        for g, tg in t.groupby('group', sort=False):
            r = tg.set_index('aggregator').in_top_k
            rows.append({'feature': f'driver: {drv} ({g})', 'true': 'yes', 'readers': tg.readers.iloc[0],
                         **{a: r[a] for a in ('mean rank', 'median rank', 'top-k votes', 'mean score', 'unanimity')}})
    fz = os.path.join(results, 'aggregator_check', 'full_zoo.csv')
    ut = os.path.join(gates_out, 'usage_test.csv')
    if os.path.exists(fz) and os.path.exists(ut):
        A = pd.read_csv(fz)
        A = A[A.dataset == cohort]
        U = pd.read_csv(ut)
        for cid in SHORTCUT_CFGS:
            r = A[A.config == cid].set_index('aggregator').admitted
            n = int(U[(U.config == cid) & U.uses].model.nunique())
            rows.append({'feature': f'shortcut: {cid}', 'true': 'no', 'readers': f'{n}/{len(p.bench_zoo())}',
                         **{a: r.get(a, np.nan) for a in ('mean rank', 'median rank', 'top-k votes', 'mean score',
                                                          'unanimity')}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cohort', required=True, choices=COHORTS)
    ap.add_argument('--stages', nargs='+', default=['fit', 'usage', 'consensus'],
                    choices=['fit', 'usage', 'consensus'])
    ap.add_argument('--check', action='store_true', help='only build the redrawn tests and print the invariants')
    ap.add_argument('--models', nargs='+', default=None, help='fit only these members (one chunk)')
    ap.add_argument('--seeds', type=int, nargs='+', default=None, help='fit only these seeds (one chunk)')
    ap.add_argument('--n-jobs', type=int, default=4, help='CPU cores for RSF (default 4; -1 = all)')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--out', default=None,
                    help='output folder (default: <runs>/analysis, or <runs>/analysis/nearcopy with --near-copies)')
    ap.add_argument('--near-copies', action='store_true',
                    help=f'also redraw every input with |r| > {NEAR_COPY_R} to a driver (found on the training split)')
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--cache', default=CACHE_DIR, help='folder with the prepared arrays')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder of the result tables (read: aggregator_check)')
    a = ap.parse_args()
    p = pipeline_for(a.cohort, runs_root=a.runs_root, cache=a.cache)
    zoo = [m for m in ZOO_ORDER if m in p.bench_zoo()]
    gates_out = p.out                                   # usage_test.csv of the shortcuts lives here
    if a.near_copies and not a.out:
        a.out = os.path.join(p.out, 'nearcopy')
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        p.out = a.out
    cache = os.path.join(p.out, 'driver_hazards')
    info_path = os.path.join(p.out, 'driver_usage.json')
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    pd.set_option('display.width', 220)

    if a.check or 'fit' in a.stages or 'usage' in a.stages:
        pt = p.planted_truth(p.calibration()['signal'])
        b = pt.make('clean', 'none')
        extra = near_copies(b['train'], pt.spec) if a.near_copies else None
        if extra is not None:
            for drv in DRIVERS:
                hits = extra[drv]
                log(f'[{a.cohort}] near-copies redrawn with the {drv} driver: {len(hits)}'
                    + (' (' + ', '.join(f'{ref_name(b["train"], r)} {v:.2f}' for r, v in hits[:6])
                       + (' ...' if len(hits) > 6 else '') + ')' if hits else ''))
        tests = redrawn_tests(b['test_iid'], pt.spec, extra=extra)
        if a.check:
            log(f'[{a.cohort}] redraw check (share of samples whose term changed; correlation with eta):')
            log(check_redraws(b['test_iid'], tests, pt.spec, pt.eta['test']).round(3).to_string(index=False))
            log(f'[{a.cohort}] information left after the redraw (largest |r| with any input of the redrawn split):')
            log(residual_information(b['test_iid'], tests, pt.spec).round(3).to_string(index=False))
            return
        with open(info_path, 'w') as f:
            json.dump({'driver_groups': pt.driver_groups, 'zoo': zoo,
                       'near_copies': None if extra is None else
                       {drv: [[ref_name(b['train'], r), round(v, 3)] for r, v in extra[drv]] for drv in DRIVERS}},
                      f, indent=1)

    if 'fit' in a.stages:
        jobs = [(m, s) for m in zoo if a.models is None or m in a.models
                for s in p.bench_seeds if a.seeds is None or s in a.seeds]
        log(f'[{a.cohort}] fit: {len(jobs)} (model, seed) runs -> {cache}')
        fit_members(p, jobs, b, tests, cache, a.n_jobs, log)

    if 'usage' in a.stages:
        hz, repro, missing = load_cached(cache, zoo)
        if missing:
            log(f'[{a.cohort}] usage skipped: no cached runs yet for {missing}. Fit them first.')
        else:
            repro.to_csv(os.path.join(p.out, 'driver_usage_refit.csv'), index=False)
            log(f'[{a.cohort}] usage: seeds per member ' + ', '.join(f'{m} {len(hz[m]["iid"])}' for m in zoo))
            U = usage_table(hz, b['test_iid'], a.n_boot)
            U.to_csv(os.path.join(p.out, 'driver_usage.csv'), index=False)
            log(U.pivot(index='model', columns='driver', values='drop').reindex(zoo).round(4).to_string())
            log('readers: ' + '; '.join(f"{d}: {' '.join(U[(U.driver == d) & U.reads].model)}" for d in DRIVERS))

    if 'consensus' in a.stages:
        u_path = os.path.join(p.out, 'driver_usage.csv')
        if not (os.path.exists(info_path) and os.path.exists(u_path)):
            log(f'[{a.cohort}] consensus skipped: run the usage stage first.')
        else:
            info = json.load(open(info_path))
            F, S = consensus_tables(p, zoo, info, pd.read_csv(u_path))
            F.to_csv(os.path.join(p.out, 'driver_consensus.csv'), index=False)
            S.to_csv(os.path.join(p.out, 'driver_subzoo.csv'), index=False)
            log(f'\n[{a.cohort}] truth x readability, full zoo: share of samples in the consensus top {K}')
            log(truth_by_readability(p, a.cohort, F, gates_out, a.results).round(2).to_string(index=False))
            log("\nsub-zoos: driver groups in the top k by readers' coverage (mean over sub-zoos)")
            log(S.pivot_table(index=['driver', 'group', 'coverage'], columns='aggregator', values='in_top_k')
                [[x for x in AGGS if x != 'lineage mean']].round(2).to_string())
    log(f'Done in {time.time() - t0:.0f} s.')


if __name__ == '__main__':
    main()
