"""
PhysioNet/CinC Challenge 2019: onset of sepsis in the ICU.

Source: https://physionet.org/content/challenge-2019/  (open access, CC BY 4.0). Put the
training data anywhere under `raw_dir`, e.g.
    data/physionet2019/training_setA/p000001.psv ...
    data/physionet2019/training_setB/p100001.psv ...
Every *.psv below raw_dir is read; the hospital system is taken from the folder name
(training_setA -> hospital A, training_setB -> hospital B).

Design (all choices are module constants or load() arguments, so they are visible and
changeable in one place):

    unit      34 clinical variables (8 vitals + 26 labs), the columns of the challenge files
    features  per variable and 4-hour block:
                value            mean of the block's measurements; if none, the last value
                                 measured earlier (carried forward); never measured -> NaN
                                 (becomes the training mean, 0, after standardisation)
                obs_fraction     share of the block's hours with a measurement
                hours_since_obs  hours since the last measurement at the block's end (cap 48)
              The last two are the MEASUREMENT PROCESS (how often clinicians order a test),
              a documented source of hospital-specific shortcuts in this dataset.
    step      one 4-hour block; up to 12 blocks (48 h) of history; delta_t in days
    sample    a landmark hour L in LANDMARKS (12, 24, 36, 48 h after ICU admission), for a
              patient still in the ICU and not yet septic at L; history = the blocks before L
    outcome   time from L to sepsis onset, in hours. The challenge labels are shifted 6 h
              early (SepsisLabel = 1 from t_sepsis - 6), so onset = first labelled hour + 6.
              Non-septic stays are censored at the end of the record; everything is
              administratively censored at 96 h. Bins (0,6], (6,12], (12,24], (24,48], (48,96];
              risk = P(sepsis within 24 h).
    globals   Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS (= L), hospital_B
    cluster   patient; 70/15/15 patient-level split stratified by hospital x ever-septic
"""

import glob
import math
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..synth import SynthSpec
from .groups import build_groups_from_spec
from .survdata import (SPLITS, Layout, SurvData, cached_splits, describe_splits, patient_split,
                      standardize_splits, time_to_bin)

VITALS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2']
LABS = ['BaseExcess', 'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN', 'Alkalinephos', 'Calcium',
        'Chloride', 'Creatinine', 'Bilirubin_direct', 'Glucose', 'Lactate', 'Magnesium', 'Phosphate',
        'Potassium', 'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC', 'Fibrinogen', 'Platelets']
VARS = VITALS + LABS
DEMOGRAPHICS = ['Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime']
GLOBALS = DEMOGRAPHICS + ['ICULOS', 'hospital_B']

BLOCK_HOURS = 4
MAX_BLOCKS = 12                       # 48 h of history
LABEL_SHIFT_HOURS = 6                 # challenge labels lead the true onset by 6 h
LANDMARKS = (12, 24, 36, 48)
TSL_CAP = 48.0
BIN_EDGES_HOURS = (0.0, 6.0, 12.0, 24.0, 48.0, 96.0)

CONFIGS = ('default',)
# Training settings of the sequence models for this cohort: set by heuristics, not tuned (no
# accuracy claims are made; the accuracy filter checks every model reaches the band). ADNI keeps the
# zoo defaults (lr 3e-4, batch 32, patience 10), chosen on ADNI's ~2,900 samples with a 31% event
# rate. Sepsis has ~21,000 training samples and a 5% event rate:
#   batch 128     ~6 events per batch instead of ~1.6: a steadier gradient for a rare event
#   lr 1e-3       scaled up with the batch size (Adam's usual default)
#   patience 15   validation C rests on ~220 events and is noisy; don't stop on a noisy dip
# The static members keep the defaults: they already adapt on validation (XGBoost's rounds, the
# additive model's penalty).
_SEQ = {'batch_size': 128, 'lr': 1e-3, 'patience': 15}
MODEL_SETTINGS = {m: dict(_SEQ) for m in ('mamba', 'transformer', 'neural_ode')}

SPLIT_KIND = 'patient'

LAYOUT = Layout(
    cohort='sepsis', unit_names=tuple(VARS), unit_types=tuple([0] * len(VITALS) + [1] * len(LABS)),
    num_unit_types=2, feature_names=('value', 'obs_fraction', 'hours_since_obs'),
    bin_edges=BIN_EDGES_HOURS, horizon_bin=2, time_unit='hours', gap_unit='days', max_gap=1.0)

# Feature groups: a variable's VALUE goes to its organ system; its measurement-process features
# (obs_fraction, hours_since_obs) of all variables form one group.
GROUP_SPEC = {
    'cardiovascular': {'units': ['HR', 'SBP', 'MAP', 'DBP', 'TroponinI'], 'feats': [0]},
    'respiratory': {'units': ['O2Sat', 'Resp', 'EtCO2', 'FiO2', 'SaO2', 'PaCO2'], 'feats': [0]},
    'temperature_inflammation': {'units': ['Temp', 'WBC'], 'feats': [0]},
    'acid_base_electrolytes': {'units': ['BaseExcess', 'HCO3', 'pH', 'Lactate', 'Chloride', 'Potassium',
                                         'Magnesium', 'Phosphate', 'Calcium', 'Glucose'], 'feats': [0]},
    'renal': {'units': ['BUN', 'Creatinine'], 'feats': [0]},
    'hepatic': {'units': ['AST', 'Alkalinephos', 'Bilirubin_direct', 'Bilirubin_total'], 'feats': [0]},
    'hematology_coagulation': {'units': ['Hct', 'Hgb', 'PTT', 'Fibrinogen', 'Platelets'], 'feats': [0]},
    'measurement_process': {'units': VARS, 'feats': [1, 2]},
    'demographics': {'globals': ['Age', 'Gender']},
    'site_admin': {'globals': ['Unit1', 'Unit2', 'HospAdmTime', 'hospital_B']},
    'icu_timing': {'globals': ['ICULOS']},          # + delta_t
}

# Planted-truth design, fixed before any benchmark run (validate.design_check tests it on the real
# data before calibration).
#   static       patient age                        -> demographics
#   interaction  temperature x respiratory rate     -> temperature_inflammation + respiratory
#   temporal     ACCELERATING RISE of heart rate over the last three blocks (12 h) -> cardiovascular
# Four distinct groups, none of them the real-data shortcut groups (measurement_process, site_admin).
SYNTH_SPEC = SynthSpec(
    cohort='sepsis', static=('glob', 'Age'),
    interaction=(('node', (VARS.index('Temp'),), 0), ('node', (VARS.index('Resp'),), 0)),
    temporal=('node', (VARS.index('HR'),), 0), default_signal=0.6, temporal_sign=-1.0)


# ---------------------------------------------------------------------------
# Raw files
# ---------------------------------------------------------------------------
def find_files(raw_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(raw_dir, '**', '*.psv'), recursive=True))
    if not files:
        raise FileNotFoundError(f"No *.psv files under {raw_dir!r}. Download the PhysioNet 2019 training "
                                "data (training_setA / training_setB) and point --raw at its folder.")
    return files


def hospital_of(path: str) -> float:
    p = path.replace('\\', '/').lower()
    if 'seta' in p:
        return 0.0
    if 'setb' in p:
        return 1.0
    return float('nan')


def _read(path: str, usecols=None) -> pd.DataFrame:
    df = pd.read_csv(path, sep='|', usecols=usecols)
    missing = [c for c in (usecols or VARS + DEMOGRAPHICS + ['SepsisLabel']) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df


def onset_hour(label: np.ndarray) -> Optional[int]:
    """True onset hour (0-based row index) from the 6-h-early challenge label, or None."""
    hit = np.flatnonzero(label == 1)
    return None if hit.size == 0 else int(hit[0]) + LABEL_SHIFT_HOURS


# ---------------------------------------------------------------------------
# One patient -> landmark samples
# ---------------------------------------------------------------------------
def patient_samples(df: pd.DataFrame, hospital: float, landmarks=LANDMARKS,
                    admin_censor: float = BIN_EDGES_HOURS[-1]) -> List[Dict]:
    X = df[VARS].to_numpy(dtype=float)                                     # [n_hours, U]
    obs = ~np.isnan(X)
    n = X.shape[0]
    idx = np.where(obs, np.arange(n)[:, None], -1)
    last_obs = np.maximum.accumulate(idx, axis=0)                          # last measured row <= t
    onset = onset_hour(df['SepsisLabel'].to_numpy())
    demo = df[DEMOGRAPHICS].to_numpy(dtype=float)
    demo = np.array([demo[np.isfinite(demo[:, j]), j][0] if np.isfinite(demo[:, j]).any() else np.nan
                     for j in range(demo.shape[1])])
    out = []
    for L in landmarks:
        if n < L:
            break                                                          # left the ICU before L
        if onset is not None:
            if onset <= L:
                break                                                      # already septic at L
            event, time = 1, float(onset - L)
        else:
            event, time = 0, float(n - L)
        if time <= 0:
            continue
        if time > admin_censor:
            event, time = 0, float(admin_censor)
        nb = min(MAX_BLOCKS, math.ceil(L / BLOCK_HOURS))
        node = np.full((len(VARS), MAX_BLOCKS, 3), 0.0)
        dt = np.zeros(MAX_BLOCKS)
        for k in range(nb):
            e = L - BLOCK_HOURS * (nb - 1 - k)
            s = max(0, e - BLOCK_HOURS)
            blk, o = X[s:e], obs[s:e]
            cnt = o.sum(axis=0)
            with np.errstate(invalid='ignore'):
                mean = np.where(cnt > 0, np.nansum(np.where(o, blk, 0.0), axis=0) / np.maximum(cnt, 1), np.nan)
            lo = last_obs[e - 1]
            carried = np.where(lo >= 0, X[np.maximum(lo, 0), np.arange(len(VARS))], np.nan)
            node[:, k, 0] = np.where(cnt > 0, mean, carried)
            node[:, k, 1] = cnt / float(e - s)
            node[:, k, 2] = np.where(lo >= 0, np.minimum(e - 1 - lo, TSL_CAP), TSL_CAP)
            dt[k] = 0.0 if k == 0 else BLOCK_HOURS / 24.0
        glob_vec = np.concatenate([demo, [float(L), hospital]])
        out.append({'node': node, 'glob': glob_vec, 'delta_t': dt, 'vlen': nb, 'event': event, 'time': time})
    return out


def _stack(samples: List[Dict], pids: List[str], name: str) -> SurvData:
    n = len(samples)
    node = np.stack([s['node'] for s in samples]).astype(np.float32) if n else np.zeros((0, len(VARS), MAX_BLOCKS, 3))
    glob_ = np.stack([s['glob'] for s in samples]).astype(np.float32) if n else np.zeros((0, len(GLOBALS)))
    time = np.array([s['time'] for s in samples], dtype=np.float64)
    return SurvData(node=node, glob=glob_, delta_t=np.stack([s['delta_t'] for s in samples]).astype(np.float32),
                    vlen=np.array([s['vlen'] for s in samples], dtype=np.int64),
                    event=np.array([s['event'] for s in samples], dtype=np.int64),
                    time_bin=time_to_bin(time, LAYOUT), time=time, patient_id=np.asarray(pids),
                    global_names=list(GLOBALS), name=name, layout=LAYOUT)


# ---------------------------------------------------------------------------
# Cohort interface
# ---------------------------------------------------------------------------
def build(raw_dir: str, max_patients: Optional[int] = 12000, landmarks=LANDMARKS, seed: int = 42,
          verbose: bool = True) -> Dict[str, SurvData]:
    files = find_files(raw_dir)
    if verbose:
        print(f"  sepsis: {len(files)} patient files under {raw_dir}")
    # pass 1: per-patient hospital and ever-septic, for the stratified patient sample and split
    hosp = np.array([hospital_of(f) for f in files])
    septic = np.array([int((_read(f, ['SepsisLabel'])['SepsisLabel'].to_numpy() == 1).any()) for f in files])
    pid = np.array([os.path.splitext(os.path.basename(f))[0] for f in files])
    strata = np.array([f'{h}_{s}' for h, s in zip(hosp, septic)])
    keep = np.arange(len(files))
    if max_patients and max_patients < len(files):
        rng = np.random.default_rng(seed)
        keep = np.sort(np.concatenate([rng.permutation(np.flatnonzero(strata == lab))[
            :int(round(max_patients * np.mean(strata == lab)))] for lab in np.unique(strata)]))
    split_of = {}
    for s, members in patient_split(pid[keep], strata[keep], seed=seed).items():
        for p in members:
            split_of[p] = s
    # pass 2: landmark samples for the kept patients
    by_split = {s: ([], []) for s in SPLITS}
    for i in keep:
        df = _read(files[i])
        for smp in patient_samples(df, hosp[i], landmarks):
            by_split[split_of[pid[i]]][0].append(smp)
            by_split[split_of[pid[i]]][1].append(pid[i])
    raw = {s: _stack(v[0], v[1], f'sepsis/{s}') for s, v in by_split.items()}
    if verbose:
        print(f"  sepsis: kept {len(keep)} patients ({septic[keep].mean():.3f} ever septic, "
              f"{np.nanmean(hosp[keep]):.3f} from hospital B)")
    return standardize_splits(raw)


def load(config: str = 'default', raw_dir: Optional[str] = None, cache_dir: str = 'cache',
         rebuild: bool = False, verbose: bool = True, max_patients: Optional[int] = 12000,
         landmarks=LANDMARKS, seed: int = 42) -> Dict[str, SurvData]:
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}")
    tag = f"sepsis_{config}_p{max_patients or 'all'}_L{'-'.join(map(str, landmarks))}_s{seed}"
    paths = {s: os.path.join(cache_dir, f'{tag}_{s}.npz') for s in SPLITS}
    if raw_dir is None and not all(os.path.exists(p) for p in paths.values()):
        raise ValueError("sepsis: no cache found; pass raw_dir (the PhysioNet 2019 training folder).")
    out = cached_splits(paths, lambda: build(raw_dir, max_patients, landmarks, seed, verbose), tag, rebuild)
    for s, d in out.items():
        d.meta.update({'cohort': 'sepsis', 'config': config, 'split': s})
    if verbose:
        describe_splits(out, f'sepsis/{config}')
    return out


def build_groups(train: SurvData) -> Dict[str, Dict]:
    return build_groups_from_spec(GROUP_SPEC, VARS, train.global_names, num_feats=3, delta_t_group='icu_timing')
