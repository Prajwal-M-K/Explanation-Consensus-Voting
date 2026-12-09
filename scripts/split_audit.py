"""Checks that no reported result depends on test-split choices, and adds the
uncertainty for driver recovery.

  (a) accuracy filter computed on the VALIDATION split: is the zoo the same as with the test split?
  (b) difficulty calibration computed on the VALIDATION split (target: XGBoost's real validation
      C-index; evaluated on the synthetic validation split): how far is the signal share from the
      one used?
  (c) driver recovery (clean configuration, mean-rank consensus) with 95% cluster-bootstrap CIs,
      and CIs for consensus minus average member and consensus minus best member.

Run from the repository root after the analyze stage of all three cohorts (CPU, ~10-20 min):
    python scripts/split_audit.py        # prints a report; writes results/split_audit/*.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from consensus_bench.analysis import gate1_epsilon_band, precision_at_k
from consensus_bench.attribution import consensus_importance, seed_mean
from consensus_bench.design import CACHE_DIR, PROXY_THRESHOLD, RESULTS_ROOT, RUNS_ROOT, SEEDS, ZOO_ORDER
from consensus_bench.experiments import ensemble_eval, load_attr
from consensus_bench.models.zoo import make_model
from consensus_bench.pipeline import pipeline_for
from consensus_bench.synth import PlantedTruth
from consensus_bench.voting import cohort_runs

N_BOOT = 1000


def calibrate_on_val(real, groups, target_c, iters=7, lo=0.05, hi=0.95):
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        b = PlantedTruth(real, groups, signal=mid).make('clean', 'none')
        c = make_model('xgb').fit(b['train'], b['val'], seed=0).evaluate(b['val'])['cindex']
        lo, hi = (mid, hi) if c < target_c else (lo, mid)
    return 0.5 * (lo + hi)


def cluster_boot(vals_by_name, pid, n_boot=N_BOOT, seed=0):
    """vals_by_name: {name: per-sample array}; returns {name: (lo, hi)} of the cluster-bootstrap mean."""
    uniq, inv = np.unique(np.asarray(pid), return_inverse=True)
    rng = np.random.default_rng(seed)
    sums = {k: np.bincount(inv, weights=np.nan_to_num(v), minlength=len(uniq)) for k, v in vals_by_name.items()}
    cnts = {k: np.bincount(inv, weights=np.isfinite(v).astype(float), minlength=len(uniq)) for k, v in vals_by_name.items()}
    draws = {k: [] for k in vals_by_name}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        for k in vals_by_name:
            draws[k].append((w * sums[k]).sum() / max((w * cnts[k]).sum(), 1e-12))
    return {k: (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) for k, d in draws.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder for the result tables')
    ap.add_argument('--cache', default=CACHE_DIR, help='folder with the prepared arrays')
    args = ap.parse_args()
    rows_gate, rows_cal, rows_dr = [], [], []
    for ds, (_, cfg) in cohort_runs(args.runs_root).items():
        p = pipeline_for(ds, runs_root=args.runs_root, cache=args.cache, bench_seeds=SEEDS)
        models = list(ZOO_ORDER)
        # (a) accuracy filter on validation vs test
        ens_val = {m: ensemble_eval(p.store, 'real', cfg, m, SEEDS, split='val') for m in models}
        g_val = gate1_epsilon_band(ens_val, n_boot=N_BOOT)
        zoo_test = json.load(open(os.path.join(p.runs, 'analysis', 'gates.json')))[cfg]['zoo']
        rows_gate.append({'dataset': ds, 'zoo_test': sorted(zoo_test), 'zoo_val': sorted(g_val['zoo']),
                          'same': sorted(zoo_test) == sorted(g_val['zoo']),
                          'val_cindex': {m: round(e['cindex'], 3) for m, e in ens_val.items()},
                          'val_band_lower': round(float(g_val['band_lower']), 3)})
        print(f"[{ds}] (a) zoo on test {sorted(zoo_test)} | on val {sorted(g_val['zoo'])} | same: {rows_gate[-1]['same']}",
              flush=True)
        # (b) calibration on validation
        sp, groups = p.splits(cfg), p.groups(cfg)
        r_used = p.calibration()['signal']
        r_val = calibrate_on_val(sp, groups, target_c=ens_val['xgb']['cindex'])
        rows_cal.append({'dataset': ds, 'signal_used': r_used, 'signal_val': r_val, 'xgb_val_target': ens_val['xgb']['cindex']})
        print(f"[{ds}] (b) signal used {r_used:.3f} | calibrated on validation {r_val:.3f}", flush=True)
        # (c) driver recovery with cluster-bootstrap CIs
        pt = p.planted_truth(r_used)
        truth = pt.truth('test', proxy_threshold=PROXY_THRESHOLD)
        zoo = [m for m in models if m in zoo_test]
        attr = load_attr(p.store, 'benchmark', 'clean', zoo, SEEDS)
        imps = {m: np.abs(seed_mean(attr[m])) for m in zoo}
        credit = truth['credit']
        prec = {m: precision_at_k(imps[m], truth['contrib'], credit) for m in zoo}
        cons = precision_at_k(consensus_importance(imps), truth['contrib'], credit)
        best = max(zoo, key=lambda m: np.nanmean(prec[m]))
        avg = np.nanmean(np.stack([prec[m] for m in zoo]), axis=0)
        vals = {'consensus': cons, 'average': avg, 'best': prec[best],
                'cons_minus_avg': cons - avg, 'cons_minus_best': cons - prec[best]}
        ci = cluster_boot(vals, pt.real['test'].patient_id)
        for k, v in vals.items():
            rows_dr.append({'dataset': ds, 'quantity': k, 'best_member': best, 'mean': float(np.nanmean(v)),
                            'ci_lo': ci[k][0], 'ci_hi': ci[k][1]})
        print(f"[{ds}] (c) " + ' | '.join(f"{k} {np.nanmean(v):.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
                                          for k, v in vals.items()), flush=True)

    out = os.path.join(args.results, 'split_audit')
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows_gate).to_csv(os.path.join(out, 'filter_on_val.csv'), index=False)
    pd.DataFrame(rows_cal).to_csv(os.path.join(out, 'calibration_on_val.csv'), index=False)
    pd.DataFrame(rows_dr).to_csv(os.path.join(out, 'driver_recovery_ci.csv'), index=False)


if __name__ == '__main__':
    main()
