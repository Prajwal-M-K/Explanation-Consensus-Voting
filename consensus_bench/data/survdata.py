"""Survival arrays shared by every cohort and every model.

Each cohort is turned into the same arrays, so the zoo, the attributor, the benchmark and the
analyses never branch on the cohort:

    node        [N, U, T, F]  standardised per-step features of U units (brain regions for ADNI,
                              clinical variables for sepsis, weather indicators for drought);
                              padded steps are 0
    glob        [N, G]        standardised index-time global features
    delta_t     [N, T]        gap since the previous step (cohort-specific unit); padding is 0
    vlen        [N]           number of real steps in the history window
    event       [N]           1 = event, 0 = censored
    time_bin    [N]           discrete-time bin of the event or censoring
    time        [N]           continuous time from the index step to event or censoring
    patient_id  [N]           clustering unit (patient or county) for splits and bootstraps

A `Layout` carries everything that differs between cohorts in these arrays: the units and their
types, the per-unit feature names, the survival bins and the risk horizon. It travels with the
data, so models and analyses read it instead of module constants.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SPLITS = ('train', 'val', 'test')
MIN_STD = 0.01      # floor for the standard deviation of a (near-)constant feature
CLIP = 10.0         # standardised values are clipped to [-CLIP, CLIP]


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    cohort: str
    unit_names: Tuple[str, ...]
    unit_types: Tuple[int, ...]          # integer type per unit (learned type embedding)
    num_unit_types: int
    feature_names: Tuple[str, ...]       # names of the F per-unit features
    bin_edges: Tuple[float, ...]         # survival bin edges in `time_unit`, starting at 0
    horizon_bin: int                     # risk is reported as P(event by the end of this bin)
    time_unit: str
    gap_unit: str                        # unit of delta_t
    max_gap: float                       # Neural-ODE gap clamp, in delta_t units

    @property
    def num_units(self) -> int:
        return len(self.unit_names)

    @property
    def num_feats(self) -> int:
        return len(self.feature_names)

    @property
    def num_bins(self) -> int:
        return len(self.bin_edges) - 1

    @property
    def edges(self) -> np.ndarray:
        return np.asarray(self.bin_edges, dtype=float)

    @property
    def horizon(self) -> float:
        return float(self.bin_edges[self.horizon_bin + 1])

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> 'Layout':
        d = json.loads(s)
        return Layout(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


# ---------------------------------------------------------------------------
# SurvData
# ---------------------------------------------------------------------------
@dataclass
class SurvData:
    node: np.ndarray
    glob: np.ndarray
    delta_t: np.ndarray
    vlen: np.ndarray
    event: np.ndarray
    time_bin: np.ndarray
    time: np.ndarray
    patient_id: np.ndarray
    global_names: List[str]
    layout: Layout
    name: str = ''
    meta: Dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.event.shape[0])

    @property
    def num_global(self) -> int:
        return int(self.glob.shape[1])

    def _new(self, idx=None, name: Optional[str] = None) -> 'SurvData':
        pick = (lambda a: a.copy()) if idx is None else (lambda a: a[idx].copy())
        return SurvData(node=pick(self.node), glob=pick(self.glob), delta_t=pick(self.delta_t),
                        vlen=pick(self.vlen), event=pick(self.event), time_bin=pick(self.time_bin),
                        time=pick(self.time), patient_id=pick(self.patient_id),
                        global_names=list(self.global_names), layout=self.layout,
                        name=self.name if name is None else name, meta=dict(self.meta))

    def copy(self, name: Optional[str] = None) -> 'SurvData':
        return self._new(None, name)

    def subset(self, idx: np.ndarray, name: Optional[str] = None) -> 'SurvData':
        return self._new(np.asarray(idx), name)

    def with_outcomes(self, event, time_bin, time, name: Optional[str] = None) -> 'SurvData':
        out = self.copy(name)
        out.event = np.asarray(event, dtype=np.int64)
        out.time_bin = np.asarray(time_bin, dtype=np.int64)
        out.time = np.asarray(time, dtype=np.float64)
        return out

    def with_globals(self, names: Sequence[str], values: Optional[np.ndarray] = None) -> 'SurvData':
        """Append global columns (zeros unless `values` [N, k] is given)."""
        out = self.copy()
        add = np.zeros((len(self), len(names)), dtype=self.glob.dtype) if values is None else values
        out.glob = np.concatenate([out.glob, add.astype(self.glob.dtype)], axis=1)
        out.global_names = list(self.global_names) + list(names)
        return out

    def global_index(self, column: str) -> int:
        return self.global_names.index(column)

    def static_features(self) -> np.ndarray:
        """[N, U*F + G]: the index-step unit features, flattened, then the globals.

        This is all the static members see. It is derived from `node` and `glob`, so any
        occlusion or planted carrier applied to the arrays reaches the static members too."""
        rows = np.arange(len(self))
        last = self.node[rows, :, self.vlen - 1, :]                    # [N, U, F]
        return np.concatenate([last.reshape(len(self), -1), self.glob], axis=1).astype(np.float32)

    def eval_template(self) -> Dict:
        """Label arrays in the layout of an evaluation dict (see models.zoo.evaluate_hazards)."""
        return {'event': self.event.astype(int), 'time': self.time.astype(float),
                'patient_id': np.asarray(self.patient_id)}

    def loader(self, batch_size: int = 64, shuffle: bool = False, seed: int = 0) -> DataLoader:
        gen = torch.Generator()
        gen.manual_seed(seed)
        return DataLoader(_ArrayDataset(self), batch_size=batch_size, shuffle=shuffle,
                          generator=gen if shuffle else None)


class _ArrayDataset(Dataset):
    """Torch view of a SurvData, for the deep members."""

    def __init__(self, d: SurvData):
        self.node = torch.from_numpy(d.node.astype(np.float32))
        self.glob = torch.from_numpy(d.glob.astype(np.float32))
        self.delta_t = torch.from_numpy(d.delta_t.astype(np.float32))
        self.vlen = torch.from_numpy(d.vlen.astype(np.int64))
        self.event = torch.from_numpy(d.event.astype(np.int64))
        self.time_bin = torch.from_numpy(d.time_bin.astype(np.int64))

    def __len__(self):
        return self.event.shape[0]

    def __getitem__(self, i):
        return {'node_features': self.node[i], 'global_features': self.glob[i],
                'delta_t': self.delta_t[i], 'visit_length': self.vlen[i],
                'event': self.event[i], 'time_bin': self.time_bin[i]}


# ---------------------------------------------------------------------------
# Helpers shared by the cohort builders
# ---------------------------------------------------------------------------
def time_to_bin(time: np.ndarray, layout: Layout) -> np.ndarray:
    """Bin index of each time: (e_k, e_{k+1}] -> k, capped at the last bin."""
    b = np.searchsorted(layout.edges[1:], np.asarray(time, dtype=float), side='left')
    return np.minimum(b, layout.num_bins - 1).astype(np.int64)


def standardize_splits(raw: Dict[str, SurvData]) -> Dict[str, SurvData]:
    """z-score node and global features with TRAINING statistics only; NaN becomes 0 (the training
    mean) after scaling; values are clipped to [-CLIP, CLIP]; padded steps stay exactly 0.

    Node statistics are per (unit, feature), over real (non-padded, non-NaN) steps."""
    tr = raw['train']
    T = tr.node.shape[2]
    real = (np.arange(T)[None, :] < tr.vlen[:, None])                       # [N, T]
    x = np.where(real[:, None, :, None], tr.node, np.nan)
    with np.errstate(all='ignore'):
        n_mu = np.nanmean(x, axis=(0, 2))                                   # [U, F]
        n_sd = np.nanstd(x, axis=(0, 2))
        g_mu = np.nanmean(tr.glob, axis=0)
        g_sd = np.nanstd(tr.glob, axis=0)
    n_mu, g_mu = np.nan_to_num(n_mu), np.nan_to_num(g_mu)
    n_sd = np.clip(np.nan_to_num(n_sd), MIN_STD, None)
    g_sd = np.clip(np.nan_to_num(g_sd), MIN_STD, None)
    out = {}
    for s, d in raw.items():
        o = d.copy()
        Ts = d.node.shape[2]
        r = (np.arange(Ts)[None, :] < d.vlen[:, None])[:, None, :, None]
        z = (d.node - n_mu[None, :, None, :]) / n_sd[None, :, None, :]
        o.node = np.where(r, np.clip(np.nan_to_num(z, nan=0.0), -CLIP, CLIP), 0.0).astype(np.float32)
        zg = (d.glob - g_mu[None, :]) / g_sd[None, :]
        o.glob = np.clip(np.nan_to_num(zg, nan=0.0), -CLIP, CLIP).astype(np.float32)
        o.meta['standardized_with'] = 'train'
        out[s] = o
    return out


def patient_split(pids: np.ndarray, strata: np.ndarray, fractions=(0.70, 0.15, 0.15),
                  seed: int = 42) -> Dict[str, np.ndarray]:
    """Assign every unique patient to train / val / test, stratified by a per-patient label."""
    rng = np.random.default_rng(seed)
    out = {s: [] for s in SPLITS}
    for lab in np.unique(strata):
        p = rng.permutation(pids[strata == lab])
        n_tr = int(round(fractions[0] * len(p)))
        n_va = int(round(fractions[1] * len(p)))
        out['train'] += list(p[:n_tr])
        out['val'] += list(p[n_tr:n_tr + n_va])
        out['test'] += list(p[n_tr + n_va:])
    return {s: np.asarray(v) for s, v in out.items()}


def baseline_hazards(d: SurvData) -> np.ndarray:
    """Empirical per-bin hazard events_k / at_risk_k (life-table estimate)."""
    K = d.layout.num_bins
    h = np.zeros(K)
    for k in range(K):
        at_risk = (d.time_bin >= k).sum()
        ev = ((d.time_bin == k) & (d.event == 1)).sum()
        h[k] = ev / max(at_risk, 1)
    return h


def describe_splits(splits: Dict[str, SurvData], label: str = '') -> None:
    """Print aggregate counts and shapes of each split."""
    for s, d in splits.items():
        print(f"  [{label}/{s}] {len(d)} samples, {len(np.unique(d.patient_id))} clusters, "
              f"events {int(d.event.sum())} ({d.event.mean():.3f}), G={d.num_global}, "
              f"U x T x F = {d.node.shape[1]} x {d.node.shape[2]} x {d.node.shape[3]}")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _save_npz(path: str, d: SurvData) -> None:
    np.savez_compressed(path, node=d.node, glob=d.glob, delta_t=d.delta_t, vlen=d.vlen,
                        event=d.event, time_bin=d.time_bin, time=d.time,
                        patient_id=d.patient_id, global_names=np.asarray(d.global_names),
                        layout=np.asarray(d.layout.to_json()))


def _load_npz(path: str, name: str, layout: Optional[Layout] = None) -> SurvData:
    """`layout` is used for cache files written without one."""
    z = np.load(path, allow_pickle=False)
    if 'layout' in z.files:
        layout = Layout.from_json(str(z['layout']))
    if layout is None:
        raise ValueError(f"{path} stores no layout; rebuild the cache.")
    time = z['time'] if 'time' in z.files else z['time_days']    # older caches name it time_days
    return SurvData(node=z['node'], glob=z['glob'], delta_t=z['delta_t'], vlen=z['vlen'],
                    event=z['event'], time_bin=z['time_bin'], time=time,
                    patient_id=z['patient_id'], global_names=[str(x) for x in z['global_names']],
                    layout=layout, name=name)


def cached_splits(paths: Dict[str, str], build: Callable[[], Dict[str, SurvData]], name_prefix: str,
                  rebuild: bool = False, layout: Optional[Layout] = None) -> Dict[str, SurvData]:
    """Load {'train', 'val', 'test'} from `paths` if all exist; otherwise call build() and cache it."""
    if not rebuild and all(os.path.exists(p) for p in paths.values()):
        return {s: _load_npz(p, f'{name_prefix}/{s}', layout) for s, p in paths.items()}
    out = build()
    for s, d in out.items():
        os.makedirs(os.path.dirname(paths[s]) or '.', exist_ok=True)
        d.name = f'{name_prefix}/{s}'
        _save_npz(paths[s], d)
    return out
