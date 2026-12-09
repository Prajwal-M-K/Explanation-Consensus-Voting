"""ADNI: conversion from mild cognitive impairment (MCI) to dementia.

Data: ADNI (https://adni.loni.usc.edu/). Access requires an approved application, and the data
cannot be redistributed, so this repository contains no ADNI data. The loader expects three
cleaned visit-level tables, one per split, in `raw_dir`:

    train_final_biovalid.csv   val_final_biovalid.csv   test_final_biovalid.csv

with one row per visit, keyed by RID (participant) and Days_from_Baseline, holding the columns
named in adni_node_mapping.json (the regional PET and MRI measures and the global columns), plus
Delta_t (days since the previous visit) and PHC_Diagnosis (1 = CN, 2 = MCI, 3 = dementia).
The participant-level split is fixed by these files.

    unit      82 Desikan-Killiany regions x 6 features (SUVR, thickness, volume and their
              longitudinal changes); 14 subcortical regions have 4 features, padded with 0
    step      one visit (irregular; delta_t in years); up to 10 visits of history
    sample    every visit with an MCI diagnosis that has at least one later visit
    outcome   time from the index visit to the first visit with a dementia diagnosis (event),
              or to the last visit (censored); 5 yearly bins; risk = P(conversion by 36 months)
    cluster   participant (no participant in two splits)

Configurations
    cog_out   the index visit's cognitive and diagnostic scores are excluded (main analysis)
    cog_in    they are re-admitted (real-data gates only)

Standardisation uses training statistics over every training visit (not only index visits).
"""

import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..synth import SynthSpec
from .groups import validate_groups
from .survdata import (MIN_STD, SPLITS, Layout, SurvData, cached_splits, describe_splits)

NODE_MAPPING = os.path.join(os.path.dirname(__file__), 'adni_node_mapping.json')
CONFIGS = ('cog_out', 'cog_in')
SPLIT_KIND = 'patient'
DATA_FILE = '{split}_final_biovalid.csv'

NUM_UNITS = 82
NUM_FEATS = 6
MAX_VISITS = 10
BIN_EDGES_MONTHS = [0, 12, 24, 36, 48, 60]
DAYS_PER_MONTH = 30.44
HORIZON_BIN = 2                                 # bins (0,12], (12,24], (24,36] months -> index 2
SUBCORTICAL_UNITS = list(range(34, 41)) + list(range(75, 82))
MCI, DEMENTIA = 1, 2                            # PHC_Diagnosis - 1

# Global columns never used as inputs: prediction targets and their metadata, diagnostic labels,
# cognitive scores and their trajectories (outcome leakage), identifiers, dates and strings,
# timing columns that duplicate delta_t, and columns that are (almost) never observed.
EXCLUDED_GLOBALS = frozenset({
    'PHC_MEM', 'TOTAL13', 'PHC_MEM_SE', 'PHC_MEM_PreciseFilter', 'PHC_Diagnosis', 'CDRSB', 'TOTSCORE',
    'PHC_EXF', 'PHC_EXF_SE', 'PHC_EXF_PreciseFilter', 'PHC_LAN', 'PHC_LAN_SE', 'PHC_LAN_PreciseFilter',
    'PHC_VSP', 'PHC_VSP_SE', 'PHC_VSP_PreciseFilter',
    'LT_PHC_MEM', 'LT_PHC_MEM_SE', 'LT_TOTSCORE', 'LT_PHC_EXF', 'LT_PHC_EXF_SE',
    'LT_PHC_LAN', 'LT_PHC_LAN_SE', 'LT_PHC_VSP', 'LT_PHC_VSP_SE',
    'RID', 'PTID', 'VISCODE', 'VISCODE2', 'PHASE', 'EXAMDATE', 'VISDATE', 'USERDATE', 'update_stamp',
    'SUBJID', 'PTDOB', 'GENOTYPE', 'APTESTDT', 'DRAWDATE', 'Platform', 'Manufacturer', 'Model',
    'PHC_SCANDATE', 'PHC_TRACER', 'PHC_ScannerBatchName', 'PHC_ScannerManufacturer', 'PHC_LONIUID',
    'PHC_ACQUISITION_START', 'PHC_ACQUISITION_END', 'ID',
    'Delta_t', 'Days_from_Baseline', 'LT_Delta_t', 'LT_Days_from_Baseline',
    'PTDOBYY', 'AT_class', 'PHC_TRACER_SUVR_WARNING',
})
# The index visit's cognitive and diagnostic scores, re-admitted in the cog_in configuration.
COGNITIVE_GLOBALS = frozenset({'PHC_MEM', 'TOTAL13', 'PHC_Diagnosis', 'CDRSB', 'TOTSCORE',
                               'PHC_EXF', 'PHC_LAN', 'PHC_VSP'})


def _mapping() -> Dict[str, List[str]]:
    with open(NODE_MAPPING) as f:
        return json.load(f)


def unit_names() -> List[str]:
    return [k for k in _mapping() if k != 'Global_Features'][:NUM_UNITS]


def global_names(config: str) -> List[str]:
    excluded = set(EXCLUDED_GLOBALS)
    if config == 'cog_in':
        excluded -= COGNITIVE_GLOBALS
    return [c for c in _mapping().get('Global_Features', []) if c not in excluded]


def layout() -> Layout:
    """82 Desikan-Killiany regions x 6 features, 5 yearly bins (in days), risk at 36 months."""
    types = [0] * NUM_UNITS
    for i in SUBCORTICAL_UNITS:
        types[i] = 1
    edges = np.array(BIN_EDGES_MONTHS, dtype=float) * DAYS_PER_MONTH
    return Layout(cohort='adni', unit_names=tuple(unit_names()), unit_types=tuple(types), num_unit_types=2,
                  feature_names=('suvr', 'thickness', 'volume', 'lt_suvr', 'lt_thickness', 'lt_volume'),
                  bin_edges=tuple(float(x) for x in edges), horizon_bin=HORIZON_BIN,
                  time_unit='days', gap_unit='years', max_gap=5.0)


# ---------------------------------------------------------------------------
# Building the arrays
# ---------------------------------------------------------------------------
def _to_float(v) -> float:
    """A cell as a number: missing or non-numeric cells become 0."""
    if pd.isna(v):
        return 0.0
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def _columns(df: pd.DataFrame, names: List[str]) -> np.ndarray:
    """[rows, len(names)] float64; a column absent from the table is all 0."""
    out = np.zeros((len(df), len(names)), dtype=np.float64)
    for j, c in enumerate(names):
        if c in df.columns:
            out[:, j] = df[c].map(_to_float).to_numpy(dtype=np.float64)
    return out


def _diagnosis(v) -> float:
    """PHC_Diagnosis (1/2/3) as a class index (0/1/2); NaN if missing or unreadable."""
    if pd.isna(v):
        return float('nan')
    try:
        return float(int(v) - 1)
    except (ValueError, TypeError):
        return float('nan')


def _visits(path: str, config: str) -> List[Dict]:
    """One record per participant: visit-level node [V, U, F] and global [V, G] arrays, gaps in
    years, days from baseline and diagnosis, visits in time order."""
    df = pd.read_csv(path, low_memory=False).sort_values(['RID', 'Days_from_Baseline'])
    mapping = {k: v for k, v in _mapping().items() if k != 'Global_Features'}
    regions = list(mapping)[:NUM_UNITS]
    glob_cols = global_names(config)
    out = []
    for rid, p in df.groupby('RID'):
        p = p.sort_values('Days_from_Baseline')
        node = np.zeros((len(p), NUM_UNITS, NUM_FEATS))
        for r, reg in enumerate(regions):
            cols = mapping[reg][:NUM_FEATS]
            node[:, r, :len(cols)] = _columns(p, cols)
        gap = (p['Delta_t'].map(lambda v: 0.0 if pd.isna(v) else float(v)).to_numpy(dtype=float) / 365.25
               if 'Delta_t' in p.columns else np.zeros(len(p)))
        days = (p['Days_from_Baseline'].map(lambda v: 0.0 if pd.isna(v) else float(v)).to_numpy(dtype=float)
                if 'Days_from_Baseline' in p.columns else np.zeros(len(p)))
        dx = (p['PHC_Diagnosis'].map(_diagnosis).to_numpy(dtype=float)
              if 'PHC_Diagnosis' in p.columns else np.full(len(p), np.nan))
        out.append({'rid': rid, 'node': node, 'glob': _columns(p, glob_cols), 'gap': gap,
                    'days': days, 'dx': dx})
    return out


def _stats(patients: List[Dict]) -> Dict[str, np.ndarray]:
    """Mean and standard deviation over every visit of every participant (training split)."""
    node = np.concatenate([p['node'] for p in patients], axis=0)
    glob = np.concatenate([p['glob'] for p in patients], axis=0)
    return {'node_mean': np.mean(node, axis=0), 'node_std': np.clip(np.std(node, axis=0), MIN_STD, None),
            'glob_mean': np.mean(glob, axis=0), 'glob_std': np.clip(np.std(glob, axis=0), MIN_STD, None)}


def survival_samples(patients: List[Dict], bin_edges_months: List[float] = BIN_EDGES_MONTHS) -> List[tuple]:
    """(participant, index visit, event, time_bin, time_days) for every MCI index visit with
    follow-up. The event is the first later visit with a dementia diagnosis; otherwise the sample
    is censored at the last visit. Samples without positive follow-up time are dropped."""
    edges = [m * DAYS_PER_MONTH for m in bin_edges_months]
    K = len(edges) - 1
    samples = []
    for pidx, p in enumerate(patients):
        V, days, dx = len(p['days']), p['days'], p['dx']
        if V < 2:
            continue
        for i in range(V - 1):
            if np.isnan(dx[i]) or int(dx[i]) != MCI:
                continue
            event, end = 0, days[i]
            for j in range(i + 1, V):
                end = days[j]
                if not np.isnan(dx[j]) and int(dx[j]) == DEMENTIA:
                    event = 1
                    break
            t = end - days[i]
            if t <= 0:
                continue
            time_bin = K - 1
            for k in range(K):
                if t <= edges[k + 1]:
                    time_bin = k
                    break
            samples.append((pidx, i, event, time_bin, float(t)))
    return samples


def _materialise(patients: List[Dict], stats: Dict, names: List[str], name: str) -> SurvData:
    samples = survival_samples(patients)
    n, T, G = len(samples), MAX_VISITS, len(names)
    node = np.zeros((n, NUM_UNITS, T, NUM_FEATS), dtype=np.float32)
    glob = np.zeros((n, G), dtype=np.float32)
    delta_t = np.zeros((n, T), dtype=np.float32)
    vlen = np.zeros(n, dtype=np.int64)
    event = np.zeros(n, dtype=np.int64)
    time_bin = np.zeros(n, dtype=np.int64)
    time = np.zeros(n, dtype=np.float64)
    pid = []
    for s, (pidx, i, ev, tb, t) in enumerate(samples):
        p = patients[pidx]
        start = max(0, i + 1 - T)
        L = i + 1 - start
        x = (p['node'][start:i + 1] - stats['node_mean']) / stats['node_std']
        node[s, :, :L, :] = np.clip(x, -10.0, 10.0).transpose(1, 0, 2)
        g = (p['glob'][i] - stats['glob_mean']) / stats['glob_std']
        glob[s] = np.clip(g, -10.0, 10.0)
        delta_t[s, :L] = p['gap'][start:i + 1]
        vlen[s], event[s], time_bin[s] = L, ev, tb
        time[s] = float(np.float32(t))           # times are stored at float32 precision
        pid.append(p['rid'])
    return SurvData(node=node, glob=glob, delta_t=delta_t, vlen=vlen, event=event, time_bin=time_bin,
                    time=time, patient_id=np.asarray(pid), global_names=list(names), layout=layout(),
                    name=name)


def build(raw_dir: str, config: str = 'cog_out') -> Dict[str, SurvData]:
    """{'train', 'val', 'test'} from the three cleaned tables (training statistics throughout)."""
    names = global_names(config)
    patients = {}
    for s in SPLITS:
        path = os.path.join(raw_dir, DATA_FILE.format(split=s))
        if not os.path.exists(path):
            raise FileNotFoundError(f"ADNI table not found: {path} (see consensus_bench/data/adni.py)")
        patients[s] = _visits(path, config)
    stats = _stats(patients['train'])
    return {s: _materialise(patients[s], stats, names, f'{config}/{s}') for s in SPLITS}


def load(config: str = 'cog_out', raw_dir: Optional[str] = None, cache_dir: str = 'cache',
         rebuild: bool = False, verbose: bool = True) -> Dict[str, SurvData]:
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}, got {config!r}")
    paths = {s: os.path.join(cache_dir, f'adni_{config}_{s}.npz') for s in SPLITS}

    def _build():
        if raw_dir is None:
            raise ValueError("ADNI cache not found; pass --raw <folder with the cleaned ADNI tables>")
        return build(raw_dir, config)

    out = cached_splits(paths, _build, config, rebuild, layout=layout())
    for s, d in out.items():
        d.meta.update({'cohort': 'adni', 'config': config, 'split': s})
    if verbose:
        describe_splits(out, f'adni/{config}')
    return out


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
# Desikan-Killiany region (hemisphere prefix stripped) -> anatomical group
REGION_GROUP = {
    'entorhinal': 'medial_temporal', 'parahippocampal': 'medial_temporal',
    'hippocampus': 'medial_temporal', 'amygdala': 'medial_temporal',
    'bankssts': 'lateral_temporal', 'fusiform': 'lateral_temporal',
    'inferiortemporal': 'lateral_temporal', 'middletemporal': 'lateral_temporal',
    'superiortemporal': 'lateral_temporal', 'temporalpole': 'lateral_temporal',
    'transversetemporal': 'lateral_temporal',
    'inferiorparietal': 'parietal', 'superiorparietal': 'parietal',
    'supramarginal': 'parietal', 'precuneus': 'parietal', 'postcentral': 'parietal',
    'caudalmiddlefrontal': 'frontal', 'frontalpole': 'frontal', 'lateralorbitofrontal': 'frontal',
    'medialorbitofrontal': 'frontal', 'parsopercularis': 'frontal', 'parsorbitalis': 'frontal',
    'parstriangularis': 'frontal', 'precentral': 'frontal', 'rostralmiddlefrontal': 'frontal',
    'superiorfrontal': 'frontal', 'paracentral': 'frontal',
    'caudalanteriorcingulate': 'cingulate_insula', 'rostralanteriorcingulate': 'cingulate_insula',
    'posteriorcingulate': 'cingulate_insula', 'isthmuscingulate': 'cingulate_insula',
    'insula': 'cingulate_insula',
    'cuneus': 'occipital', 'lateraloccipital': 'occipital', 'lingual': 'occipital',
    'pericalcarine': 'occipital',
    'caudate': 'subcortical', 'putamen': 'subcortical', 'pallidum': 'subcortical',
    'thalamus': 'subcortical', 'accumbens': 'subcortical',
}

# Global columns (after stripping an 'LT_' prefix) -> group, first match wins. Global regional
# SUVRs join their region's anatomical group, so occluding a group removes both copies.
GLOBAL_RULES = [
    (r'^(PHC_MEM|TOTAL13|PHC_Diagnosis|CDRSB|TOTSCORE|PHC_EXF|PHC_LAN|PHC_VSP)$', 'cognitive'),
    (r'^(AB42_RAW|PHC_AB42|Tau_RAW|PHC_Tau|pTau_RAW|PHC_pTau|PHC_SCeNS_.*)$', 'csf'),
    (r'^(APOE4|PHS|CIR)$', 'genetics'),
    (r'^(Months_from_Baseline|PHC_Visit)$', 'visit_timing'),
    (r'^(SITEID|ID|PTSOURCE|AP.*|PHC_ACQUISITION_TIME|PHC_QC_.*|PHC_COMPLIANT_.*|'
     r'PHC_INJECTED_DOSE|PHC_DYNAMIC|PHC_FieldSgth|PHC_LONIUID)$', 'site_acquisition'),
    (r'^(PHC_Age_.*|PHC_Sex|PHC_Race|PHC_Ethnicity|PHC_Education|PTGENDER|PTHAND|PTEDUCAT|'
     r'PTNOTRT|PTRTYR|PTHOME|PTTLANG|PTPLANG|PTADDX)$', 'demographics'),
    (r'^(GAAIN_SUMMARY_SUVR|NPDKA_SUMMARY_SUVR|META_TEMPORAL_SUVR|B\d+_SUVR)$', 'pet_composites'),
    (r'^(HIPPOCAMPUS_SUVR|AMYGDALA_SUVR)$', 'medial_temporal'),
    (r'^(ACCUMBENS_AREA_SUVR|CAUDATE_SUVR|PALLIDUM_SUVR|PUTAMEN_SUVR|THALAMUS_PROPER_SUVR|'
     r'(LEFT_|RIGHT_)?VENTRALDC_SUVR|(Left|Right)\.VentralDC_combat|SubCortGrayVol_combat)$', 'subcortical'),
    (r'.*_SUVR$', 'pet_reference_other'),
    (r'.*_combat$', 'global_structure'),
]

GROUP_ORDER = ['medial_temporal', 'lateral_temporal', 'parietal', 'frontal', 'cingulate_insula',
               'occipital', 'subcortical', 'pet_composites', 'pet_reference_other',
               'global_structure', 'csf', 'genetics', 'demographics', 'site_acquisition',
               'visit_timing', 'cognitive', 'other']


def _global_group(name: str) -> str:
    base = name[3:] if name.startswith('LT_') else name
    m = re.match(r'^CTX_([A-Z]+)_SUVR$', base)
    if m and m.group(1).lower() in REGION_GROUP:
        return REGION_GROUP[m.group(1).lower()]
    for pattern, group in GLOBAL_RULES:
        if re.match(pattern, base):
            return group
    return 'other'


def build_groups(train: SurvData) -> Dict[str, Dict]:
    """Anatomical and clinical groups for one configuration (its global column list)."""
    groups = {g: {'nodes': [], 'globals': [], 'delta_t': False} for g in GROUP_ORDER}
    for r, reg in enumerate(unit_names()):
        groups[REGION_GROUP[reg.split('_', 1)[1]]]['nodes'].append(r)     # strip lh_ / rh_
    for j, name in enumerate(train.global_names):
        groups[_global_group(name)]['globals'].append(j)
    groups['visit_timing']['delta_t'] = True
    groups = {g: v for g, v in groups.items() if v['nodes'] or v['globals'] or v['delta_t']}
    validate_groups(groups, len(train.global_names), NUM_UNITS, NUM_FEATS)
    return groups


# ---------------------------------------------------------------------------
# Planted-truth design
# ---------------------------------------------------------------------------
HIPPOCAMPUS = (34, 75)                  # left / right hippocampus
SUBCORTICAL_VOLUME = 1                  # feature 1 of a subcortical unit is its volume

SYNTH_SPEC = SynthSpec(
    cohort='adni', static=('glob', 'PHC_pTau'),
    interaction=(('glob', 'APOE4'), ('glob', 'GAAIN_SUMMARY_SUVR')),
    temporal=('node', HIPPOCAMPUS, SUBCORTICAL_VOLUME),
    # three uninformative columns are overwritten by the carriers
    carriers={'universal': ['PTHAND'], 'highorder': ['APAMBTEMP', 'APRESAMP']},
    default_signal=0.73)

MODEL_SETTINGS: Dict[str, Dict] = {}
