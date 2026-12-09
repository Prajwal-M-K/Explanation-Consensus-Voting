"""The whole pipeline for one cohort, from the command line, resumable.

Stages, in this order (see consensus_bench/pipeline.py):
    data  real  gates  calibrate  benchmark  analyze

Usage (from the repository root)
    python scripts/run_cohort.py --cohort sepsis --raw data/physionet2019 --stages data
    python scripts/run_cohort.py --cohort sepsis --stages real gates calibrate benchmark analyze
    python scripts/run_cohort.py --cohort drought --raw data/droughted --stages data
    python scripts/run_cohort.py --cohort adni --raw data/adni --stages data
    python scripts/run_cohort.py --cohort sepsis --smoke --fixtures   # wiring check on fake data, CPU

Outputs go to runs/<cohort>/ (change with --runs-root or --runs); prepared arrays to cache/.
"""

import argparse
import shutil
import sys
import time

from consensus_bench.data.registry import COHORTS
from consensus_bench.design import CACHE_DIR, RUNS_ROOT
from consensus_bench.models.zoo import ZOO_NAMES
from consensus_bench.pipeline import STAGES, Pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cohort', required=True, choices=COHORTS)
    ap.add_argument('--stages', nargs='+', default=None, choices=STAGES)
    ap.add_argument('--raw', default=None, help='raw data folder (only needed to build the cache)')
    ap.add_argument('--config', default=None)
    ap.add_argument('--runs-root', default=RUNS_ROOT, help='folder holding one runs folder per cohort')
    ap.add_argument('--runs', default=None, help='runs folder of this cohort (default: <runs-root>/<cohort>)')
    ap.add_argument('--out', default=None, help='analysis output folder (default: <runs>/analysis)')
    ap.add_argument('--cache', default=CACHE_DIR, help='folder for the prepared arrays')
    ap.add_argument('--rebuild', action='store_true', help='rebuild the cached arrays from the raw files')
    ap.add_argument('--models', nargs='+', default=None, choices=ZOO_NAMES)
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    ap.add_argument('--bench-seeds', type=int, nargs='+', default=None)
    ap.add_argument('--target-c', type=float, default=None, help='calibration target (default: real XGBoost C)')
    ap.add_argument('--max-patients', type=int, default=12000, help='sepsis: patients sampled (stratified)')
    ap.add_argument('--n-counties', type=int, default=600, help='drought: counties sampled')
    ap.add_argument('--landmark-every', type=int, default=None, help='drought: weeks between landmarks')
    ap.add_argument('--quick', action='store_true', help='fewer bootstrap draws in gates / analyze')
    ap.add_argument('--smoke', action='store_true', help='tiny budgets on small subsets in a temporary folder')
    ap.add_argument('--fixtures', action='store_true', help='use generated fake raw data (sepsis / drought)')
    ap.add_argument('--accept-design', action='store_true',
                    help='calibrate even though the design check asked for review')
    args = ap.parse_args()
    if args.fixtures and args.cohort == 'adni':
        sys.exit('--fixtures is for the sepsis / drought cohorts.')
    stages = args.stages or (STAGES if args.smoke else ['data'])
    p = Pipeline(args)
    t0 = time.time()
    res = None
    try:
        for st in STAGES:
            if st in stages:
                print(f'\n===== {args.cohort}: stage {st} =====')
                r = getattr(p, f'stage_{st}')()
                if st == 'analyze':
                    res = r
        if args.smoke and res is not None and set(STAGES) <= set(stages):
            p.smoke_checks(res)
    finally:
        if p.tmp and args.smoke:
            shutil.rmtree(p.tmp, ignore_errors=True)
    print(f'Done in {time.time() - t0:.0f} s.')


if __name__ == '__main__':
    main()
