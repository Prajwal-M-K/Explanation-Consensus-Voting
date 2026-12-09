"""Small fake raw datasets in the exact on-disk formats of PhysioNet 2019 and DroughtED, for
testing the loaders and the pipeline without downloading anything.

    python -m consensus_bench.data.fixtures --out fixtures_data   # writes {physionet2019,droughted}

The data are random but not structureless (sepsis risk rises with heart-rate trend and
differs by hospital; lab ordering differs by hospital; drought follows a precipitation
deficit), so tiny models learn something and the pipeline's outputs are not all-NaN.
The numbers mean nothing.
"""

import argparse
import os

import numpy as np
import pandas as pd

from .drought import WEATHER
from .sepsis import LABS, VITALS


def make_sepsis(out_dir: str, n_patients: int = 240, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    root = os.path.join(out_dir, 'physionet2019')
    for hosp in ('A', 'B'):
        os.makedirs(os.path.join(root, f'training_set{hosp}'), exist_ok=True)
    for i in range(n_patients):
        hosp = 'A' if i % 2 == 0 else 'B'
        n = int(rng.integers(20, 120))
        trend = rng.normal(0, 1)
        septic = rng.random() < (0.25 if hosp == 'A' else 0.12) + 0.1 * (trend > 0.5)
        onset = int(rng.integers(14, max(15, n - 2))) if septic and n > 16 else None
        t = np.arange(n)
        hr = 80 + 3 * trend * t / 10 + rng.normal(0, 4, n) + (np.clip(t - (onset or 10 ** 6) + 12, 0, None) * 1.5)
        cols = {}
        for v in VITALS:
            base = {'HR': hr}.get(v, rng.normal(50, 10) + rng.normal(0, 3, n))
            mask = rng.random(n) < (0.95 if v != 'EtCO2' else 0.2)
            cols[v] = np.where(mask, base, np.nan)
        lab_p = 0.08 if hosp == 'A' else 0.03
        for v in LABS:
            mask = rng.random(n) < lab_p
            cols[v] = np.where(mask, rng.normal(10, 2, n), np.nan)
        df = pd.DataFrame(cols)
        df['Age'] = rng.integers(20, 90)
        df['Gender'] = rng.integers(0, 2)
        unit = rng.integers(0, 3)
        df['Unit1'] = np.nan if unit == 2 else float(unit == 0)
        df['Unit2'] = np.nan if unit == 2 else float(unit == 1)
        df['HospAdmTime'] = -abs(rng.normal(10, 20))
        df['ICULOS'] = t + 1
        lab = np.zeros(n, dtype=int)
        if onset is not None:
            lab[max(0, onset - 6):] = 1
        df['SepsisLabel'] = lab
        pid = f'p{(0 if hosp == "A" else 100000) + i:06d}'
        df.to_csv(os.path.join(root, f'training_set{hosp}', f'{pid}.psv'), sep='|', index=False, na_rep='NaN')
    return root


def make_drought(out_dir: str, n_counties: int = 40, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    root = os.path.join(out_dir, 'droughted')
    os.makedirs(root, exist_ok=True)
    fips = np.arange(1001, 1001 + n_counties)
    soil = pd.DataFrame({'fips': fips, 'lat': rng.uniform(25, 48, n_counties),
                         'lon': rng.uniform(-124, -67, n_counties), 'elevation': rng.uniform(0, 2500, n_counties)})
    for k in range(1, 9):
        soil[f'slope{k}'] = rng.random(n_counties)
    for a in ('aspectN', 'aspectE', 'aspectS', 'aspectW', 'aspectUnknown'):
        soil[a] = rng.random(n_counties)
    for c in ('WAT_LAND', 'NVG_LAND', 'URB_LAND', 'GRS_LAND', 'FOR_LAND', 'CULTRF_LAND', 'CULTIR_LAND', 'CULT_LAND'):
        soil[c] = rng.random(n_counties)
    for k in range(1, 8):
        soil[f'SQ{k}'] = rng.integers(1, 7, n_counties)
    soil.to_csv(os.path.join(root, 'soil_data.csv'), index=False)
    periods = {'train_timeseries.csv': ('2000-01-04', '2003-12-30'),
               'validation_timeseries.csv': ('2004-01-06', '2004-12-28'),
               'test_timeseries.csv': ('2005-01-04', '2005-12-27')}
    for fname, (a, b) in periods.items():
        days = pd.date_range(a, b, freq='D')
        rows = []
        for f in fips:
            dryness = rng.normal(0, 1)
            prec = np.clip(rng.gamma(0.6, 3.0, len(days)) - 0.3 * dryness, 0, None)
            deficit = pd.Series(1.5 - prec).rolling(60, min_periods=1).mean().to_numpy()
            score_daily = np.clip(np.round(2.5 * (deficit + 0.2 * dryness)), 0, 5)
            df = pd.DataFrame({'fips': f, 'date': days.strftime('%Y-%m-%d')})
            for w in WEATHER:
                df[w] = prec if w == 'PRECTOT' else rng.normal(10, 3, len(days)) + (deficit * 2 if 'T2M' in w else 0)
            score = np.full(len(days), np.nan)
            weekly = np.flatnonzero(days.day_of_week == 1)               # Tuesdays, as the Drought Monitor
            score[weekly] = score_daily[weekly]
            df['score'] = score
            rows.append(df)
        pd.concat(rows).to_csv(os.path.join(root, fname), index=False)
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='fixtures_data')
    args = ap.parse_args()
    print('sepsis :', make_sepsis(args.out))
    print('drought:', make_drought(args.out))


if __name__ == '__main__':
    main()
