"""
DroughtED: onset of drought in US counties, 2000-2020.

Source: Kaggle "Predict Droughts using Weather & Soil Data" (Minixhofer et al., ICML 2021
Climate Change AI workshop). Put the four CSVs anywhere under `raw_dir`:
    train_timeseries.csv, validation_timeseries.csv, test_timeseries.csv, soil_data.csv
Time-series columns: fips, date, 18 NASA POWER indicators (daily), score (US Drought
Monitor, weekly; NaN on other days). The Kaggle split is by PERIOD, so the same counties
appear in every split (SPLIT_KIND = 'temporal'): the task is forecasting the future of
known counties, and the county is the clustering unit for every bootstrap.

Design (module constants / load() arguments):

    unit      18 weather indicators + the Drought Monitor score itself (19 units)
    features  per unit and week:  weather: weekly-mean ANOMALY, weekly range (max - min of daily values)
                                   score:  weekly score, change since the previous week
              The anomaly is the weekly mean minus the county's own seasonal climatology (a
              two-harmonic fit per county and indicator on the TRAINING period only). Drought is a
              departure from normal (the logic of SPI / SPEI); raw levels would also make the
              inputs near-copies of location and season (surface pressure falls with elevation almost exactly;
              temperature ~ day of year), which breaks the planted-driver answer key.
    step      one Drought Monitor week (7 days ending on the score date); up to 13 weeks of
              history; delta_t in months
    sample    a landmark week for a county that is NOT in drought at that week
              (score < ONSET_THRESHOLD); landmarks every LANDMARK_EVERY weeks from a random
              per-county offset (seeded), so seasons are covered
    outcome   weeks until the first week with score >= ONSET_THRESHOLD (onset of D1, moderate drought);
              censored at the end of the split's period; administratively censored at 52
              weeks. Bins (0,4], (4,8], (8,13], (13,26], (26,52]; risk = P(onset within 13 weeks)
    globals   static soil / terrain / land-cover / location columns of soil_data.csv,
              season (sine / cosine of the landmark's day of year), current_score
    cluster   county (fips)

Score encoding (confirmed in the DroughtED paper, Sec. 3): 0 = None, 1 = D0, 2 = D1 (moderate),
   3 = D2, 4 = D3, 5 = D4. ONSET_THRESHOLD = 1.5 is "rounded category >= D1": identical to
   score >= 2 if the scores are whole numbers, and the usual rounding if any are fractional.
   The data stage prints the share of non-integer scores.
!! The drought monitor's own score history is an input (unit USDM_score + current_score):
   drought persistence is a real-data shortcut every architecture can read, the
   counterpart of ADNI's study-phase proxy.
"""

import glob
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..synth import SynthSpec
from .groups import build_groups_from_spec
from .survdata import (SPLITS, Layout, SurvData, cached_splits, describe_splits, standardize_splits,
                      time_to_bin)

WEATHER = ['PRECTOT', 'PS', 'QV2M', 'T2M', 'T2MDEW', 'T2MWET', 'T2M_MAX', 'T2M_MIN', 'T2M_RANGE', 'TS',
           'WS10M', 'WS10M_MAX', 'WS10M_MIN', 'WS10M_RANGE', 'WS50M', 'WS50M_MAX', 'WS50M_MIN', 'WS50M_RANGE']
ALIASES = {'PRECTOTCORR': 'PRECTOT'}          # NASA POWER renamed precipitation in 2021
UNITS = WEATHER + ['USDM_score']
PRECIPITATION = ['PRECTOT']                                      # water supply
HUMIDITY = ['QV2M', 'T2MDEW']                                    # atmospheric moisture
TEMPERATURE = ['T2M', 'T2M_MAX', 'T2M_MIN', 'T2M_RANGE', 'TS', 'T2MWET']   # wet-bulb is a temperature
WIND_PRESSURE = ['PS', 'WS10M', 'WS10M_MAX', 'WS10M_MIN', 'WS10M_RANGE', 'WS50M', 'WS50M_MAX', 'WS50M_MIN', 'WS50M_RANGE']
FILES = {'train': 'train_timeseries.csv', 'val': 'validation_timeseries.csv', 'test': 'test_timeseries.csv'}
SOIL_FILE = 'soil_data.csv'

ONSET_THRESHOLD = 1.5                  # rounded category >= D1 (see the module note)
HARMONICS = 2                          # seasonal climatology: annual + semi-annual cycle
MAX_WEEKS = 13                         # history window
LANDMARK_EVERY = 13                    # weeks between landmarks of one county
MIN_HISTORY = 4                        # weeks of history required at a landmark
BIN_EDGES_WEEKS = (0.0, 4.0, 8.0, 13.0, 26.0, 52.0)
DAYS_PER_MONTH = 30.44

CONFIGS = ('default',)
# Training settings of the sequence models for this cohort: set by heuristics, not tuned (no
# accuracy claims are made; the accuracy filter checks every model reaches the band). ADNI keeps the
# zoo defaults (lr 3e-4, batch 32, patience 10), chosen on ADNI's ~2,900 samples. Drought has ~31,500
# training samples:
#   batch 128     4x fewer, steadier steps per epoch on a 10x larger dataset
#   lr 1e-3       scaled up with the batch size (Adam's usual default)
#   patience 10   validation C rests on ~1,400 events, so it is far less noisy than sepsis
# The static members keep the defaults: they already adapt on validation.
_SEQ = {'batch_size': 128, 'lr': 1e-3, 'patience': 10}
MODEL_SETTINGS = {m: dict(_SEQ) for m in ('mamba', 'transformer', 'neural_ode')}
# RSF: fit on times rounded up to whole weeks (the data's native resolution; all bin edges are whole
# weeks). The synthetic benchmark times are continuous with ~15,000 events, and a survival forest
# stores one value per distinct time in every node (~1 GB per tree otherwise).
MODEL_SETTINGS['rsf'] = {'time_resolution': 1.0}

SPLIT_KIND = 'temporal'

_types = {**{u: 0 for u in PRECIPITATION + HUMIDITY}, **{u: 1 for u in TEMPERATURE},
          **{u: 2 for u in WIND_PRESSURE}, 'USDM_score': 3}
LAYOUT = Layout(
    cohort='drought', unit_names=tuple(UNITS), unit_types=tuple(_types[u] for u in UNITS), num_unit_types=4,
    feature_names=('weekly_anomaly_or_score', 'weekly_range_or_change'), bin_edges=BIN_EDGES_WEEKS,
    horizon_bin=2, time_unit='weeks', gap_unit='months', max_gap=1.0)

# Planted-truth design, fixed before any benchmark run (validate.design_check tests it on the real
# data before calibration).
#   static       county elevation                                        -> location
#   interaction  precipitation anomaly x maximum-temperature anomaly     -> precipitation + temperature
#                (compound hot-and-dry weeks)
#   temporal     ACCELERATING DECLINE of specific humidity over the last three weeks -> humidity
#                (the flash-drought signature)
# Four distinct groups, none of them the real-data shortcut group (drought_monitor).
SYNTH_SPEC = SynthSpec(
    cohort='drought', static=('glob', 'elevation'),
    interaction=(('node', (UNITS.index('PRECTOT'),), 0), ('node', (UNITS.index('T2M_MAX'),), 0)),
    temporal=('node', (UNITS.index('QV2M'),), 0), default_signal=0.6, temporal_sign=1.0,
    interaction_sign=-1.0)                     # dry (negative) x hot (positive) -> higher risk


# ---------------------------------------------------------------------------
# Raw files
# ---------------------------------------------------------------------------
def find(raw_dir: str, name: str) -> str:
    hits = glob.glob(os.path.join(raw_dir, '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {raw_dir!r} (download the DroughtED Kaggle files).")
    return hits[0]


def read_soil(raw_dir: str) -> pd.DataFrame:
    soil = pd.read_csv(find(raw_dir, SOIL_FILE))
    if 'fips' not in soil.columns:
        raise ValueError(f"{SOIL_FILE}: no 'fips' column; columns are {list(soil.columns)[:12]} ...")
    if SYNTH_SPEC.static[1] not in soil.columns:
        raise ValueError(f"{SOIL_FILE}: the static planted driver column {SYNTH_SPEC.static[1]!r} is missing; "
                         f"choose another column in drought.SYNTH_SPEC. Columns: {list(soil.columns)}")
    soil = soil.drop_duplicates('fips').set_index('fips')
    return soil.select_dtypes(include=[np.number]).astype(float)


def read_timeseries(path: str, fips_keep: set, chunksize: int = 1_000_000) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if c in ('fips', 'date', 'score') or c in WEATHER or c in ALIASES]
    rename = {a: b for a, b in ALIASES.items() if a in header}
    present = set(header) | set(rename.values())
    missing = sorted((set(WEATHER) | {'fips', 'date', 'score'}) - present)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    parts = []
    for ch in pd.read_csv(path, usecols=cols, chunksize=chunksize):
        parts.append(ch[ch['fips'].isin(fips_keep)])
    df = pd.concat(parts, ignore_index=True).rename(columns=rename)
    df['date'] = pd.to_datetime(df['date'])
    return df.sort_values(['fips', 'date']).reset_index(drop=True)


# ---------------------------------------------------------------------------
# One county -> weekly arrays -> landmark samples
# ---------------------------------------------------------------------------
def county_weeks(g: pd.DataFrame):
    """Weekly blocks ending on each score date: features [K, U, 2], scores [K], dates [K]."""
    has = g['score'].notna().to_numpy()
    wdates = g['date'].to_numpy()[has]
    scores = g['score'].to_numpy(dtype=float)[has]
    K = len(wdates)
    feats = np.full((K, len(UNITS), 2), np.nan)
    if K == 0:
        return feats, scores, wdates
    day_week = np.searchsorted(wdates, g['date'].to_numpy(), side='left')    # day -> week ending on/after it
    W = g[WEATHER].to_numpy(dtype=float)
    ok = day_week < K
    frame = pd.DataFrame(W[ok], columns=WEATHER)
    frame['w'] = day_week[ok]
    agg = frame.groupby('w')[WEATHER].agg(['mean', 'max', 'min'])
    for j, c in enumerate(WEATHER):
        feats[agg.index.to_numpy(), j, 0] = agg[(c, 'mean')].to_numpy()
        feats[agg.index.to_numpy(), j, 1] = (agg[(c, 'max')] - agg[(c, 'min')]).to_numpy()
    feats[:, -1, 0] = scores
    feats[:, -1, 1] = np.concatenate([[0.0], np.diff(scores)])
    return feats, scores, wdates


def _harmonics(wdates) -> np.ndarray:
    """[K, 1 + 2 * HARMONICS] seasonal design matrix of the week-ending dates."""
    w = 2 * np.pi * pd.DatetimeIndex(wdates).day_of_year.to_numpy() / 365.25
    return np.column_stack([np.ones_like(w)] + [f(h * w) for h in range(1, HARMONICS + 1) for f in (np.sin, np.cos)])


def fit_climatology(feats: np.ndarray, wdates) -> np.ndarray:
    """Per-indicator seasonal cycle of the weekly means, fitted on one county's TRAINING weeks:
    coefficients [1 + 2 * HARMONICS, len(WEATHER)]."""
    X, Y = _harmonics(wdates), feats[:, :len(WEATHER), 0]
    ok = np.isfinite(Y).all(axis=1)
    if ok.sum() < 3 * X.shape[1]:
        raise ValueError(f"only {ok.sum()} complete training weeks; cannot fit the seasonal climatology")
    return np.linalg.lstsq(X[ok], Y[ok], rcond=None)[0]


def to_anomalies(feats: np.ndarray, wdates, coef: np.ndarray) -> np.ndarray:
    out = feats.copy()
    out[:, :len(WEATHER), 0] -= _harmonics(wdates) @ coef
    return out


def county_samples(feats, scores, wdates, soil_row: np.ndarray, rng: np.random.Generator,
                   threshold: float = ONSET_THRESHOLD, every: int = LANDMARK_EVERY,
                   admin_censor: float = BIN_EDGES_WEEKS[-1]) -> List[Dict]:
    K = len(scores)
    out = []
    start = MIN_HISTORY - 1 + int(rng.integers(every))
    for k in range(start, K - 1, every):
        if not np.isfinite(scores[k]) or scores[k] >= threshold:
            continue                                                   # in drought now: not at risk
        fut = np.flatnonzero(scores[k + 1:] >= threshold)
        if fut.size:
            event, time = 1, float(fut[0] + 1)
        else:
            event, time = 0, float(K - 1 - k)
        if time <= 0:
            continue
        if time > admin_censor:
            event, time = 0, float(admin_censor)
        s0 = max(0, k - MAX_WEEKS + 1)
        nb = k - s0 + 1
        node = np.zeros((len(UNITS), MAX_WEEKS, 2))
        node[:, :nb, :] = np.transpose(feats[s0:k + 1], (1, 0, 2))
        dt = np.zeros(MAX_WEEKS)
        gaps = np.diff(wdates[s0:k + 1]).astype('timedelta64[D]').astype(float) / DAYS_PER_MONTH
        dt[1:nb] = gaps
        doy = pd.Timestamp(wdates[k]).day_of_year
        season = [np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]
        glob_vec = np.concatenate([soil_row, season, [scores[k]]])
        out.append({'node': node, 'glob': glob_vec, 'delta_t': dt, 'vlen': nb, 'event': event, 'time': time})
    return out


def _stack(samples, pids, names, name) -> SurvData:
    time = np.array([s['time'] for s in samples], dtype=np.float64)
    return SurvData(node=np.stack([s['node'] for s in samples]).astype(np.float32),
                    glob=np.stack([s['glob'] for s in samples]).astype(np.float32),
                    delta_t=np.stack([s['delta_t'] for s in samples]).astype(np.float32),
                    vlen=np.array([s['vlen'] for s in samples], dtype=np.int64),
                    event=np.array([s['event'] for s in samples], dtype=np.int64),
                    time_bin=time_to_bin(time, LAYOUT), time=time, patient_id=np.asarray(pids),
                    global_names=list(names), name=name, layout=LAYOUT)


# ---------------------------------------------------------------------------
# Cohort interface
# ---------------------------------------------------------------------------
def build(raw_dir: str, n_counties: Optional[int] = 600, seed: int = 42, threshold: float = ONSET_THRESHOLD,
          every: int = LANDMARK_EVERY, max_samples: Optional[int] = None, verbose: bool = True
          ) -> Dict[str, SurvData]:
    soil = read_soil(raw_dir)
    fips = np.array(sorted(soil.index))
    rng = np.random.default_rng(seed)
    keep = fips if not n_counties or n_counties >= len(fips) else np.sort(rng.choice(fips, n_counties, replace=False))
    names = list(soil.columns) + ['week_sin', 'week_cos', 'current_score']
    raw, clim = {}, {}
    for s in SPLITS:                                   # train first: it defines the climatology
        df = read_timeseries(find(raw_dir, FILES[s]), set(keep.tolist()))
        if df['score'].notna().sum() == 0:
            raise ValueError(f"{FILES[s]}: the score column is empty; this split cannot be labelled.")
        if verbose:
            vals = df['score'].dropna()
            print(f"  drought/{s}: {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}, "
                  f"{df['fips'].nunique()} counties, {len(df)} days; score range "
                  f"[{vals.min():.2f}, {vals.max():.2f}], non-integer scores {(vals % 1 != 0).mean():.3f}, "
                  f"share >= {threshold}: {(vals >= threshold).mean():.3f}")
        samples, pids = [], []
        no_clim = 0
        crng = np.random.default_rng(seed + SPLITS.index(s) + 1)
        for f, g in df.groupby('fips', sort=True):
            if f not in soil.index:
                continue
            feats, scores, wdates = county_weeks(g)
            if s == 'train':
                clim[f] = fit_climatology(feats, wdates)
            if f not in clim:
                no_clim += 1
                continue
            feats = to_anomalies(feats, wdates, clim[f])
            for smp in county_samples(feats, scores, wdates, soil.loc[f].to_numpy(), crng, threshold, every):
                samples.append(smp)
                pids.append(int(f))
        if no_clim and verbose:
            print(f"  drought/{s}: skipped {no_clim} counties absent from the training period (no climatology)")
        if not samples:
            raise ValueError(f"drought/{s}: no at-risk landmark weeks found.")
        if max_samples and len(samples) > max_samples:
            pick = np.sort(np.random.default_rng(seed).choice(len(samples), max_samples, replace=False))
            samples, pids = [samples[i] for i in pick], [pids[i] for i in pick]
        raw[s] = _stack(samples, pids, names, f'drought/{s}')
    return standardize_splits(raw)


def load(config: str = 'default', raw_dir: Optional[str] = None, cache_dir: str = 'cache',
         rebuild: bool = False, verbose: bool = True, n_counties: Optional[int] = 600, seed: int = 42,
         threshold: float = ONSET_THRESHOLD, every: int = LANDMARK_EVERY,
         max_samples: Optional[int] = None) -> Dict[str, SurvData]:
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}")
    tag = (f"drought_{config}_anom{HARMONICS}_c{n_counties or 'all'}_th{threshold:g}_e{every}_"
           f"m{max_samples or 'all'}_s{seed}")
    paths = {s: os.path.join(cache_dir, f'{tag}_{s}.npz') for s in SPLITS}
    if raw_dir is None and not all(os.path.exists(p) for p in paths.values()):
        raise ValueError("drought: no cache found; pass raw_dir (the folder with the DroughtED CSVs).")
    out = cached_splits(paths, lambda: build(raw_dir, n_counties, seed, threshold, every, max_samples, verbose),
                        tag, rebuild)
    for s, d in out.items():
        d.meta.update({'cohort': 'drought', 'config': config, 'split': s})
    if verbose:
        describe_splits(out, f'drought/{config}')
    return out


def build_groups(train: SurvData) -> Dict[str, Dict]:
    names = train.global_names

    def match(pattern):
        return [c for c in names if re.search(pattern, c, flags=re.I)]

    loc = match(r'^(lat|lon|elevation)$')
    terrain = match(r'^(slope|aspect)')
    land = match(r'_LAND$')
    sq = match(r'^SQ\d')
    season = ['week_sin', 'week_cos']
    used = set(loc + terrain + land + sq + season + ['current_score'])
    spec = {
        'precipitation': {'units': PRECIPITATION},
        'humidity': {'units': HUMIDITY},
        'temperature': {'units': TEMPERATURE},
        'wind_pressure': {'units': WIND_PRESSURE},
        'drought_monitor': {'units': ['USDM_score'], 'globals': ['current_score']},
        'location': {'globals': loc},
        'terrain': {'globals': terrain},
        'land_cover': {'globals': land},
        'soil_quality': {'globals': sq},
        'soil_other': {'globals': [c for c in names if c not in used]},
        'season': {'globals': season},             # + delta_t
    }
    return build_groups_from_spec(spec, UNITS, names, num_feats=2, delta_t_group='season')
