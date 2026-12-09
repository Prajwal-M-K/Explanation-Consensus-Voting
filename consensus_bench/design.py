"""Study design shared by the pipeline and the analysis scripts.

Everything here was fixed before the results were seen.
"""

import json
import os
from typing import List

COHORTS = ('adni', 'sepsis', 'drought')

# Feature configuration analysed for each cohort (ADNI also has 'cog_in', with the index-visit
# cognitive scores re-admitted, which only enters the real-data gates).
MAIN_CONFIG = {'adni': 'cog_out', 'sepsis': 'default', 'drought': 'default'}

# Model order used by every analysis. The consensus averages rank arrays, and exact ties in the
# averaged ranks are broken by argsort, which depends (at the 1e-16 level) on summation order. One
# fixed order keeps the results exactly reproducible and the three cohorts comparable.
ZOO_ORDER = ['mamba', 'rsf', 'neural_ode', 'xgb', 'additive', 'transformer']
SEEDS = [0, 42, 123, 720, 1024]

# Architectural lineages, for the lineage-balanced consensus.
LINEAGE = {'mamba': 'ttg_frame', 'transformer': 'ttg_frame', 'neural_ode': 'ode',
           'rsf': 'trees', 'xgb': 'trees', 'additive': 'additive'}

# A group holding an input with |r| above this against a driver input counts as a near-copy
# (proxy-aware answer key).
PROXY_THRESHOLD = 0.8

# Size of the consensus top k: the three planted drivers span four groups.
TOP_K = 4

# Gap-driver experiment: the driver's weight, the name of its benchmark world, and the strength of
# the temporal shortcut whose users rank it like the gap driver's readers do (matched comparison).
GAP_WEIGHT = 2.0
GAP_WORLD = f'gap_w{GAP_WEIGHT:g}'
MATCHED = {'adni': 'temporal_strong', 'sepsis': 'temporal_medium', 'drought': 'temporal_medium'}

FAMILIES = ('universal', 'highorder', 'temporal')
STRENGTH_NAMES = ('weak', 'medium', 'strong')
SHORTCUT_CONFIGS = [f'{f}_{s}' for f in FAMILIES for s in STRENGTH_NAMES]

# Default folders, relative to the working directory (run the scripts from the repository root).
DATA_ROOT = 'data'
CACHE_DIR = 'cache'
RUNS_ROOT = 'runs'
RESULTS_ROOT = 'results'


def runs_dir(cohort: str, root: str = RUNS_ROOT) -> str:
    """The run folder of a cohort: <root>/<cohort>."""
    return os.path.join(root, cohort)


def gate_zoo(runs: str, config: str) -> List[str]:
    """The models that passed the accuracy filter (from the gates stage), in ZOO_ORDER."""
    with open(os.path.join(runs, 'analysis', 'gates.json')) as f:
        zoo = json.load(f)[config]['zoo']
    return [m for m in ZOO_ORDER if m in zoo]
