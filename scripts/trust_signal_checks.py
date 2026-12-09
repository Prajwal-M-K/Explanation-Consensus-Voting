"""Two checks on why the agreement trust signal collapses under a strong universal shortcut on ADNI
and sepsis but not on drought (point estimates; mean over members of the within-member Spearman
between agreement with the leave-one-out consensus and precision@k, proxy-aware key).

  base     as in the analysis
  check 1  correctness computed WITHOUT the shortcut's slot (precision over the remaining groups)
  check 2  ADNI / sepsis recomputed on a four-member zoo: mamba, transformer, neural_ode, xgb

Run from the repository root after the analyze stage of all three cohorts (CPU, a few minutes):
    python scripts/trust_signal_checks.py      # prints a table; writes results/trust_signal_checks/output.txt
"""
import argparse
import json
import os

import numpy as np

from consensus_bench.analysis import _spearman, precision_at_k
from consensus_bench.attribution import consensus_importance, rowwise_spearman, seed_mean
from consensus_bench.design import CACHE_DIR, PROXY_THRESHOLD, RESULTS_ROOT, RUNS_ROOT, SEEDS
from consensus_bench.experiments import load_attr
from consensus_bench.pipeline import pipeline_for
from consensus_bench.voting import cohort_runs

CFGS = ['clean', 'universal_weak', 'universal_medium', 'universal_strong']
FOUR_MEMBER = ['mamba', 'transformer', 'neural_ode', 'xgb']


def c3(attr_seeds, models, truth, drop_col=None):
    imps = {m: np.abs(seed_mean(attr_seeds[m])) for m in models}
    contrib, credit = truth['contrib'], truth['credit']
    if drop_col is not None:
        keep = [g for g in range(contrib.shape[1]) if g != drop_col]
        imps_c = {m: v[:, keep] for m, v in imps.items()}
        contrib, credit = contrib[:, keep], credit[:, keep]
    else:
        imps_c = imps
    rhos = []
    for m in models:
        agree = rowwise_spearman(imps[m], consensus_importance(imps, exclude=m))
        corr = precision_at_k(imps_c[m], contrib, credit)
        ok = np.isfinite(agree) & np.isfinite(corr)
        rhos.append(_spearman(agree[ok], corr[ok]))
    return float(np.mean(rhos))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder for the result tables')
    ap.add_argument('--cache', default=CACHE_DIR, help='folder with the prepared arrays')
    args = ap.parse_args()
    lines = []

    def say(s):
        print(s)
        lines.append(s)

    for ds, (_, cfg_real) in cohort_runs(args.runs_root).items():
        p = pipeline_for(ds, runs_root=args.runs_root, cache=args.cache, bench_seeds=SEEDS)
        pt = p.planted_truth(p.calibration()['signal'])
        truth = pt.truth('test', proxy_threshold=PROXY_THRESHOLD)
        zoo = json.load(open(os.path.join(p.runs, 'analysis', 'gates.json')))[cfg_real]['zoo']   # gates order
        attrs = {c: load_attr(p.store, 'benchmark', c, zoo, SEEDS) for c in CFGS}
        assert attrs['clean']['_groups'] == truth['groups'], 'group order mismatch'
        j = truth['groups'].index('shortcut_universal')
        zoos = [('zoo', zoo)] + ([('four-member', FOUR_MEMBER)] if ds != 'drought' else [])
        for label, models in zoos:
            base = [c3(attrs[c], models, truth) for c in CFGS]
            ch1 = [c3(attrs[c], models, truth, drop_col=j) for c in CFGS]
            say(f"{ds:8s} {label:12s} base  " + '  '.join(f'{v:.3f}' for v in base))
            say(f"{ds:8s} {label:12s} chk1  " + '  '.join(f'{v:.3f}' for v in ch1))
    say('columns: clean, universal weak, medium, strong')
    out = os.path.join(args.results, 'trust_signal_checks')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'output.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
