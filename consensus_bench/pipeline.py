"""The pipeline for one cohort, as resumable stages (scripts/run_cohort.py is its command line).

    data       build or load the cohort, feature groups, validation report, design check of the
               planted drivers                                                  CPU, minutes
    real       train the zoo on the real outcomes, with attributions            GPU, heavy
    gates      accuracy filter (validation C-index band) and agreement against
               the cross-seed noise floor                                       CPU, minutes
    calibrate  benchmark difficulty: XGBoost on the clean benchmark reaches
               its real-data C-index                                            CPU, minutes
    benchmark  train the zoo on the 10 planted-truth configurations             GPU, heavy
    analyze    shortcut usage test, failure boundary (plain, lineage-balanced,
               sub-zoos), driver recovery (strict, proxy-aware), agreement as a
               reliability signal within model                                  CPU, 10-30 min

Every training stage saves each run as it finishes and skips completed runs on a rerun, so an
interrupted stage is continued by running it again. Outputs go to <runs_root>/<cohort>/: the run
store, feature_groups_<config>.json, benchmark_calibration.json and analysis/ (CSV tables and
summary.md).
"""

import json
import os
import sys
import tempfile
import time
from argparse import Namespace
from typing import Dict, List

import numpy as np
import pandas as pd

from .analysis import (driver_recovery, failure_boundary, gate1_epsilon_band, gate2_consensus,
                       plot_subzoo_boundary, reliability_by_model, shortcut_usage_test, subzoo_boundary)
from .attribution import consensus_importance, seed_mean
from .data.groups import save_groups
from .data.registry import build_groups, configs, load_cohort, model_settings, split_kind
from .data.validate import design_check, validate_splits
from .design import CACHE_DIR, LINEAGE, PROXY_THRESHOLD, RUNS_ROOT, SEEDS, ZOO_ORDER, runs_dir
from .experiments import ensemble_eval, load_attr, load_evals, run_sweep
from .models.zoo import default_device
from .store import RunStore
from .synth import BENCHMARK_CONFIGS, PlantedTruth, calibrate_signal_to_model, config_id

STAGES = ['data', 'real', 'gates', 'calibrate', 'benchmark', 'analyze']
# Tiny training budgets for the smoke run (wiring check only)
SMOKE_KW = {'mamba': {'max_epochs': 1}, 'transformer': {'max_epochs': 1}, 'neural_ode': {'max_epochs': 1},
            'rsf': {'n_estimators': 20}, 'xgb': {'max_rounds': 40},
            'additive': {'max_steps': 60, 'lambdas': (1e-1,)}}


def md_table(df: pd.DataFrame, fmt: str = '{:.3f}') -> str:
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for row in df.itertuples(index=False):
        lines.append('| ' + ' | '.join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in row) + ' |')
    return '\n'.join(lines)


def _subset(splits, sizes, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for s, d in splits.items():
        n = min(sizes[s], len(d))
        out[s] = d.subset(np.sort(rng.choice(len(d), size=n, replace=False)))
    return out


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.cohort = args.cohort
        self.tmp = None
        if args.smoke and not args.runs:
            self.tmp = tempfile.mkdtemp(prefix=f'{self.cohort}_smoke_')
        self.runs = args.runs or (os.path.join(self.tmp, 'runs') if self.tmp else runs_dir(self.cohort, args.runs_root))
        self.cache = os.path.join(self.tmp, 'cache') if self.tmp else args.cache
        self.out = args.out or os.path.join(self.runs, 'analysis')
        os.makedirs(self.out, exist_ok=True)
        self.store = RunStore(self.runs)
        self.device = default_device()
        self.models = args.models or list(ZOO_ORDER)
        self.seeds = args.seeds or ([0, 1] if args.smoke else SEEDS)
        self.bench_seeds = args.bench_seeds or ([0, 1] if args.smoke else SEEDS)
        self.model_kw = SMOKE_KW if args.smoke else (model_settings(self.cohort) or None)
        self.configs = [args.config] if args.config else list(configs(self.cohort))
        self.main_config = self.configs[0]
        self.bench_configs = ([BENCHMARK_CONFIGS[0]] + [(f, 'strong') for f in ('universal', 'highorder', 'temporal')]
                              if args.smoke else BENCHMARK_CONFIGS)
        raw = args.raw
        if args.fixtures:
            from .data import fixtures
            base = os.path.join(self.tmp or tempfile.mkdtemp(prefix='fixtures_'), 'fixtures')
            raw = (fixtures.make_sepsis(base, n_patients=120) if self.cohort == 'sepsis'
                   else fixtures.make_drought(base, n_counties=16))
        self.raw = raw
        self._splits, self._groups = {}, {}

    # ---- checks ---------------------------------------------------------------------------------
    def check_outcomes(self, stage: str, configs: List[str], models: List[str], seeds: List[int]) -> None:
        """Every run of a configuration must have been trained and scored on the same outcomes."""
        bad = []
        for cid in configs:
            ref = None
            for m in models:
                for sd in seeds:
                    if not self.store.exists(stage, cid, m, sd):
                        continue
                    _, arr = self.store.load(stage, cid, m, sd)
                    key = [k for k in arr if k.startswith('event_')][0]
                    cur = (arr[key], arr[key.replace('event_', 'time_')])
                    if ref is None:
                        ref = cur
                    elif not (np.array_equal(cur[0], ref[0]) and np.array_equal(cur[1], ref[1])):
                        bad.append(f'{cid}/{m}_s{sd}')
        if bad:
            sys.exit(f"{len(bad)} runs were scored on different outcomes than the rest of their configuration "
                     f"(e.g. {bad[:5]}). Delete those runs and rerun the training stage before analysing.")

    # ---- data access ---------------------------------------------------------------------------
    def load_kw(self) -> Dict:
        a = self.args
        kw = {}
        if self.cohort == 'sepsis':
            kw['max_patients'] = None if a.fixtures else a.max_patients
        if self.cohort == 'drought':
            kw['n_counties'] = None if a.fixtures else a.n_counties
            if a.landmark_every:
                kw['every'] = a.landmark_every
            elif a.fixtures:
                kw['every'] = 4
        return kw

    def splits(self, config: str):
        if config not in self._splits:
            sp = load_cohort(self.cohort, config, raw_dir=self.raw, cache_dir=self.cache,
                             rebuild=self.args.rebuild, verbose=True, **self.load_kw())
            if self.args.smoke and not self.args.fixtures:
                sp = _subset(sp, {'train': 400, 'val': 150, 'test': 150})
            self._splits[config] = sp
            self._groups[config] = build_groups(self.cohort, sp['train'])
        return self._splits[config]

    def groups(self, config: str):
        self.splits(config)
        return self._groups[config]

    def planted_truth(self, signal: float) -> PlantedTruth:
        return PlantedTruth(self.splits(self.main_config), self.groups(self.main_config), signal=signal)

    def calibration(self) -> Dict:
        p = os.path.join(self.runs, 'benchmark_calibration.json')
        if not os.path.exists(p):
            sys.exit(f"{p} not found: run the 'calibrate' stage first.")
        return json.load(open(p))

    def gates_info(self) -> Dict:
        p = os.path.join(self.out, 'gates.json')
        return json.load(open(p)) if os.path.exists(p) else {}

    def bench_zoo(self) -> List[str]:
        g = self.gates_info().get(self.main_config)
        if g and g.get('passed') and not self.args.models:
            return [m for m in self.models if m in g['zoo']]
        return list(self.models)

    # ---- stages ----------------------------------------------------------------------------------
    def stage_data(self):
        for c in self.configs:
            sp = self.splits(c)
            g = self.groups(c)
            names = list(sp['train'].layout.unit_names)
            save_groups(g, sp['train'].global_names, names, os.path.join(self.runs, f'feature_groups_{c}.json'))
            rep = validate_splits(sp, g, split_kind(self.cohort), min_events=5 if self.args.smoke else 50)
            with open(os.path.join(self.out, f'validation_{c}.json'), 'w') as f:
                json.dump(rep, f, indent=1, default=str)
            if rep['errors']:
                sys.exit(f"Validation failed for {self.cohort}/{c}; fix the data before training.")
            if c == self.main_config and self.cohort != 'adni':
                dc = design_check(sp['train'], g, threshold=PROXY_THRESHOLD)
                with open(os.path.join(self.out, 'design_check.json'), 'w') as f:
                    json.dump(dc, f, indent=1, default=str)

    def stage_real(self):
        for c in self.configs:
            sp = self.splits(c)
            run_sweep(self.store, 'real', c, self.models, self.seeds, sp['train'], sp['val'],
                      {'val': sp['val'], 'test': sp['test']}, groups=self.groups(c), attr_split='test',
                      device=self.device, model_kw=self.model_kw)

    def stage_gates(self):
        info, md = {}, [f'# {self.cohort}: real-data gates\n']
        n_boot = 100 if self.args.smoke or self.args.quick else 2000
        for c in self.configs:
            sp = self.splits(c)
            # Zoo membership is decided on the VALIDATION split; the test split is only reported.
            ens = {m: ensemble_eval(self.store, 'real', c, m, self.seeds) for m in self.models}
            ens_val = {m: ensemble_eval(self.store, 'real', c, m, self.seeds, split='val') for m in self.models}
            per_seed = {m: [e['cindex'] for e in load_evals(self.store, 'real', c, m, self.seeds, split='val')]
                        for m in self.models}
            g1 = gate1_epsilon_band(ens_val, per_seed, n_boot=n_boot)
            g1['table']['test_cindex'] = g1['table']['model'].map({m: e['cindex'] for m, e in ens.items()})
            g1['table'].to_csv(os.path.join(self.out, f'gate1_{c}.csv'), index=False)
            zoo = g1['zoo'] if len(g1['zoo']) >= 3 else self.models
            attr = load_attr(self.store, 'real', c, zoo, self.seeds)
            g2 = gate2_consensus(attr, sp['test'].patient_id, attr['_groups'],
                                 n_perm=20 if self.args.smoke else 200, n_boot=n_boot)
            imps = {m: np.abs(seed_mean(attr[m])) for m in zoo}
            names = attr['_groups']
            bal = consensus_importance(imps, families={m: LINEAGE[m] for m in zoo}).mean(axis=0)
            info[c] = {'zoo': g1['zoo'], 'passed': g1['passed'], 'best': g1['best'],
                       'xgb_cindex': float(ens['xgb']['cindex']) if 'xgb' in ens else None,
                       'cross_architecture': g2['cross_architecture'], 'cross_seed_floor': g2['cross_seed_floor'],
                       'rx_signed': g2['rx_signed'], 'null_q975': g2['null_q975'],
                       'consensus_ranking': g2['consensus_ranking'],
                       'consensus_ranking_balanced': [names[j] for j in np.argsort(-bal)],
                       'model_rankings': g2['model_rankings']}
            t = g1['table'][['model', 'family', 'cindex', 'ci_lo', 'ci_hi', 'in_band', 'test_cindex']].rename(
                columns={'cindex': 'val_cindex', 'ci_lo': 'val_ci_lo', 'ci_hi': 'val_ci_hi'})
            md += [f'## {c}', '', f"Gate 1 (on the validation split): {'PASS' if g1['passed'] else 'FAIL'} "
                   f"(best {g1['best']}); zoo {g1['zoo']}",
                   '', md_table(t), '',
                   f"Gate 2: cross-architecture {g2['cross_architecture']['mean']:.3f} "
                   f"{np.round(g2['cross_architecture']['ci95'], 3)} vs cross-seed floor "
                   f"{g2['cross_seed_floor']['mean']:.3f} {np.round(g2['cross_seed_floor']['ci95'], 3)}; "
                   f"R(x) {g2['rx_signed']['mean']:.3f}; null 97.5% {g2['null_q975']:.3f}", '',
                   f"Consensus ranking: {', '.join(g2['consensus_ranking'][:6])}",
                   f"Lineage-balanced: {', '.join(info[c]['consensus_ranking_balanced'][:6])}", '']
            for m, r in g2['model_rankings'].items():
                md.append(f"- {m}: {', '.join(r[:3])}")
            md.append('')
            print('\n'.join(md[-(len(g2['model_rankings']) + 12):]))
        with open(os.path.join(self.out, 'gates.json'), 'w') as f:
            json.dump(info, f, indent=1, default=float)
        with open(os.path.join(self.out, 'gates.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(md))

    def stage_calibrate(self):
        c = self.main_config
        cal_path = os.path.join(self.runs, 'benchmark_calibration.json')
        if os.path.exists(cal_path) and not self.args.smoke:
            # The calibration fixes the synthetic outcomes; changing it under existing benchmark runs
            # would mix two different fake worlds. Delete the file to recalibrate deliberately.
            print(f"Calibration already exists ({cal_path}, signal {self.calibration()['signal']:.3f}); kept.")
            return
        dc_path = os.path.join(self.out, 'design_check.json')
        if self.cohort != 'adni' and not (self.args.smoke or self.args.accept_design):
            if not os.path.exists(dc_path):
                sys.exit("No design_check.json: run the 'data' stage first.")
            if json.load(open(dc_path))['status'] != 'PASS':
                sys.exit(f"The planted-truth design needs review ({dc_path}); pass --accept-design to calibrate "
                         "anyway. The 'real' and 'gates' stages do not depend on it and can go ahead.")
        target = self.args.target_c or self.gates_info().get(c, {}).get('xgb_cindex')
        if target is None:
            sys.exit("No target C-index: run the 'gates' stage first, or pass --target-c.")
        kw = SMOKE_KW['xgb'] if self.args.smoke else None
        sig = calibrate_signal_to_model(self.splits(c), self.groups(c), target_c=target,
                                        iters=2 if self.args.smoke else 7, model_kw=kw)
        pt = self.planted_truth(sig)
        rep = pt.sanity()
        print(f"signal r = {sig:.3f} (target XGBoost C {target:.3f}); driver groups {pt.driver_groups}")
        for s in ('train', 'val', 'test'):
            print(f"  {s:5s} oracle C {rep[s]['oracle_c']:.3f} | event rate {rep[s]['event_rate']:.3f} "
                  f"(real {rep[s]['real_event_rate']:.3f}) | events/bin {rep[s]['events_per_bin']} "
                  f"(real {rep[s]['real_events_per_bin']}) | temporal-driver coverage {rep[s]['temporal_driver_coverage']:.2f}")
        with open(os.path.join(self.runs, 'benchmark_calibration.json'), 'w') as f:
            json.dump({'signal': sig, 'target_c': target, 'sanity': rep,
                       'driver_groups': pt.driver_groups}, f, default=float, indent=1)

    def stage_benchmark(self):
        pt = self.planted_truth(self.calibration()['signal'])
        zoo = self.bench_zoo()
        for fam, st in self.bench_configs:
            cid = config_id(fam, st)
            b = pt.make(fam, st)
            models = list(zoo) + ([m for m in ('mamba', 'neural_ode') if m not in zoo] if cid == 'clean' else [])
            run_sweep(self.store, 'benchmark', cid, models, self.bench_seeds, b['train'], b['val'],
                      {'test_iid': b['test_iid'], 'test_shift': b['test_shift']}, groups=pt.groups,
                      attr_split='test_iid', device=self.device, model_kw=self.model_kw)
            del b

    def stage_analyze(self):
        a = self.args
        t0 = time.time()
        n_boot_usage, n_boot_c3 = (100, 50) if (a.smoke or a.quick) else (1000, 300)
        pt = self.planted_truth(self.calibration()['signal'])
        zoo = self.bench_zoo()
        self.check_outcomes('benchmark', [config_id(f, st) for f, st in self.bench_configs],
                            list(dict.fromkeys(zoo + ['mamba', 'neural_ode'])), self.bench_seeds)
        seeds = self.bench_seeds
        cfgs = [config_id(f, s) for f, s in self.bench_configs]
        shortcut_cfgs = [c for c in cfgs if c != 'clean']
        truth = pt.truth('test', proxy_threshold=PROXY_THRESHOLD)
        pid = pt.real['test'].patient_id
        bench_attr = {c: load_attr(self.store, 'benchmark', c, zoo, seeds) for c in cfgs}
        metas = {config_id(f, s): pt.meta(f, s) for f, s in self.bench_configs}
        n_drivers = len({g for gs in truth['driver_groups'].values() for g in gs})
        lineage = {m: LINEAGE[m] for m in zoo}
        md = [f'# Analysis: {self.cohort}\n',
              f"Zoo {zoo}; benchmark seeds {seeds}; signal r = {pt.signal:.3f}; driver groups {pt.driver_groups}.", '']

        print(f'[1/5] shortcut usage ({n_boot_usage} bootstrap draws) ...')
        usage = shortcut_usage_test(self.store, 'benchmark', shortcut_cfgs, zoo, seeds, n_boot=n_boot_usage)
        usage.to_csv(os.path.join(self.out, 'usage_test.csv'), index=False)
        users = {c: usage[(usage.config == c) & usage.uses].model.tolist() for c in shortcut_cfgs}
        piv = usage.pivot(index='config', columns='model', values='drop').loc[shortcut_cfgs, zoo]
        flag = usage.pivot(index='config', columns='model', values='uses').loc[shortcut_cfgs, zoo]
        shown = piv.round(4).astype(str) + np.where(flag, ' *', '')
        md += ['## 1. Which models use which shortcut', '',
               'Drop in C-index when the shortcut is scrambled (iid minus shifted test, seed ensemble). '
               '`*` = uses it: cluster-bootstrap one-sided p < 0.05 and drop > 0.002.', '',
               md_table(shown.reset_index()), '']

        print('[2/5] failure boundary (plain and lineage-balanced) ...')
        keep = ['config', 'coverage', 'coverage_empirical', 'exploited_by', 'consensus_rank', 'clean_rank',
                'consensus_admits_topk']
        fb = failure_boundary(bench_attr, metas, n_drivers=n_drivers, users=users)
        fbb = failure_boundary(bench_attr, metas, n_drivers=n_drivers, users=users, families=lineage)
        fb.to_csv(os.path.join(self.out, 'c2_plain.csv'), index=False)
        fbb.to_csv(os.path.join(self.out, 'c2_balanced.csv'), index=False)
        both = fb[keep].merge(fbb[['config', 'consensus_rank', 'consensus_admits_topk']], on='config',
                              suffixes=('', '_balanced'))
        md += ['## 2. Failure boundary (C2)', '', md_table(both), '']

        print('[3/5] sub-zoo boundary ...')
        sz = subzoo_boundary(bench_attr, metas, users, n_drivers=n_drivers)
        sz.to_csv(os.path.join(self.out, 'subzoo.csv'), index=False)
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            ax = plot_subzoo_boundary(sz)
            ax.figure.tight_layout()
            ax.figure.savefig(os.path.join(self.out, 'subzoo.png'), dpi=150)
            plt.close(ax.figure)
        except Exception as e:
            print('   (plot skipped:', e, ')')
        if (sz.n_users > 0).any():
            agg = (sz[sz.n_users > 0].groupby(['family', 'coverage'], as_index=False)
                     .agg(admitted=('admitted', 'mean'), n_subzoos=('admitted', 'size')))
            agg['coverage'] = agg['coverage'].round(3)
            md += ['## 3. Failure boundary on a fine coverage axis (sub-zoo analysis)', '', md_table(agg), '']

        print('[4/5] driver recovery (strict and proxy-aware) ...')
        rows = []
        for key, use_credit in [('strict', False), ('proxy-aware', True)]:
            for bal in (False, True):
                r = driver_recovery(bench_attr['clean'], truth, use_credit=use_credit,
                                    families=lineage if bal else None)
                rows.append({'answer_key': key, 'consensus': 'balanced' if bal else 'plain',
                             'consensus_precision': r['consensus'], 'average_model': r['average_model'],
                             'best_model': r['best_model'], 'best_value': r['best_model_value'],
                             'chance': r['chance'], **{f'p_{m}': v for m, v in r['per_model'].items()}})
        dr = pd.DataFrame(rows)
        dr.to_csv(os.path.join(self.out, 'driver_recovery.csv'), index=False)
        md += ['## 4. Driver recovery on the clean configuration (precision@k)', '',
               f"Proxy groups credited (|corr| > {PROXY_THRESHOLD}): {truth['proxy_groups']}.", '', md_table(dr), '']

        print(f'[5/5] C3 within model ({n_boot_c3} bootstrap draws per estimate) ...')
        c3 = []
        for c in cfgs:
            df = reliability_by_model(bench_attr[c], truth, pid, use_credit=True, n_boot=n_boot_c3)
            df.insert(0, 'config', c)
            c3.append(df)
        c3 = pd.concat(c3, ignore_index=True)
        c3.to_csv(os.path.join(self.out, 'c3_by_model.csv'), index=False)
        s = c3.groupby(['config', 'predictor'])['rho'].mean().unstack('predictor').reindex(cfgs).reset_index()
        md += ['## 5. C3: does agreement predict correctness? (within model, proxy-aware key)', '', md_table(s), '',
               md_table(c3[c3.config == 'clean'][['model', 'predictor', 'rho', 'rho_lo', 'rho_hi', 'auc']]), '']

        gi = self.gates_info()
        if gi:
            md += ['## Real data (from the gates stage)', '']
            for c, g in gi.items():
                md += [f"- **{c}**: zoo {g['zoo']} (gate 1 {'PASS' if g['passed'] else 'FAIL'}); cross-architecture "
                       f"{g['cross_architecture']['mean']:.3f} vs cross-seed {g['cross_seed_floor']['mean']:.3f}; "
                       f"consensus top-5: {', '.join(g['consensus_ranking'][:5])}"]
            md.append('')
        md.append(f'_Generated by the analyze stage in {time.time() - t0:.0f} s._')
        with open(os.path.join(self.out, 'summary.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(md) + '\n')
        print(f"Analysis written to {self.out}/ (start with summary.md).")
        return {'usage': usage, 'fb': fb, 'dr': dr, 'c3': c3, 'bench_attr': bench_attr}

    # ---- smoke checks -------------------------------------------------------------------------
    def smoke_checks(self, res):
        attr = load_attr(self.store, 'real', self.main_config, self.models, self.seeds)
        for m in self.models:
            assert np.abs(attr[m]).sum() > 0, f'{m}: all-zero real attribution'
        names = res['bench_attr']['temporal_strong']['_groups']
        tg = names.index('shortcut_temporal')
        for m in ('rsf', 'xgb', 'additive'):
            if m in res['bench_attr']['temporal_strong']:
                assert np.all(res['bench_attr']['temporal_strong'][m][:, :, tg] == 0), \
                    f'{m} (static) has non-zero attribution on the temporal carrier'
        m2 = self.store.load_model('real', self.main_config, 'mamba', self.seeds[0], device='cpu')
        _, arr = self.store.load('real', self.main_config, 'mamba', self.seeds[0])
        assert np.allclose(m2.predict_hazards(self.splits(self.main_config)['test']), arr['hazards_test'], atol=1e-5)
        print('\nSMOKE RUN PASSED')


def pipeline_for(cohort: str, runs_root: str = RUNS_ROOT, cache: str = CACHE_DIR, **overrides) -> Pipeline:
    """The pipeline of a cohort with the default (full-run) settings, for the analysis scripts."""
    args = Namespace(cohort=cohort, smoke=False, runs=None, runs_root=runs_root, cache=cache, out=None,
                     models=None, seeds=None, bench_seeds=None, config=None, fixtures=False, raw=None,
                     rebuild=False, max_patients=12000, n_counties=600, landmark_every=None, quick=False,
                     target_c=None, accept_design=False)
    for k, v in overrides.items():
        setattr(args, k, v)
    return Pipeline(args)
