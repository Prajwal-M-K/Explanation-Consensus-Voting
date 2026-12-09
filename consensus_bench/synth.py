"""Planted-truth benchmark generator.

Keeps the REAL inputs of every sample and replaces the outcomes with synthetic ones generated from
a written-down model, so the true drivers are known by construction. Shortcuts are then planted in
dedicated carrier inputs: correlated with the synthetic outcome in train, validation and the iid
test split, but not part of the outcome model (they are derived from the outcome, never the
reverse), and decorrelated in a separate shifted test split.

Outcome model (log-normal accelerated failure time)
    eta   = standardised weighted sum of the driver terms (higher = higher risk)
    log T = mu0 + s * ( -sqrt(r) * eta + sqrt(1 - r) * eps ),   eps ~ N(0, 1)
    observed: event if T <= C (each sample's real-style follow-up), else censored at C
  mu0 and s are fitted by maximum likelihood to the REAL event times, so the timing of synthetic
  events matches the cohort at every difficulty level. The one difficulty knob is r, the share of
  log-time variance explained by the drivers.

True drivers (per cohort, in a SynthSpec)
    static       one index-time input
    interaction  product of two index-time inputs
    temporal     curvature of one unit feature over the last three steps,
                 -[(x_t - x_{t-1}) - (x_{t-1} - x_{t-2})]
  An input is a global column ('glob', name) or a unit feature at the index step
  ('node', units, feature; averaged over the listed units). The temporal driver is the curvature
  of a trajectory, the statistic the index step reveals least; it is zero for samples with fewer
  than three steps.

Shortcut families (decreasing share of the zoo that can read them)
    universal   one global column                                       every member
    highorder   sign(a * b) of two global columns; a and b are each
                independent of the outcome, only their product is not   not the additive member
    temporal    step spacing: every real gap multiplied by exp(0.5 u)   sequence members only
  Carriers: ADNI overwrites three uninformative columns; the other cohorts get three dedicated
  columns appended to the globals, so their real inputs are never altered. All three carriers
  exist in EVERY configuration; inactive ones hold pure noise, so each carrier's rank in the clean
  configuration is its null reference. Strength = correlation rho between the carrier latent u and
  the early-event score. Which members actually use a shortcut is measured, not assumed
  (analysis.shortcut_usage_test).

Configurations: clean + 3 families x 3 strengths = 10. The synthetic outcomes are identical across
configurations (fixed outcome seed), so configurations differ only in the planted shortcut.

Gap-driver world (PlantedTruth(gap_weight=w), w > 0; scripts/gap_driver.py)
  A separate world with a fourth true driver planted in the step gaps, the temporal shortcut's
  channel. Each sample gets a latent g ~ N(0, 1) (fixed seed); every real gap is multiplied by
  exp(0.5 g), exactly as the temporal shortcut stretches them, and w * g is added to the risk index
  before it is standardised. The gaps group then holds a true driver instead of a shortcut: same
  group, same distribution, same possible readers, opposite causal role. Its outcomes differ from
  the main world's, so it has only the clean configuration, stored under its own stage. Its shifted
  test redraws the gaps independently of the outcome, which is the usage test for the driver.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data.groups import group_cells, move_to_new_group
from .data.survdata import SurvData
from .survival import concordance_index

DRIVER_WEIGHTS = {'static': 1.0, 'interaction': 1.0, 'temporal': 1.0}
FAMILIES = ['universal', 'highorder', 'temporal']
CARRIER_GROUP = {f: f'shortcut_{f}' for f in FAMILIES}
STRENGTHS = {'weak': 0.3, 'medium': 0.6, 'strong': 0.9}
TEMPORAL_GAMMA = 0.5
BENCHMARK_CONFIGS = [('clean', 'none')] + [(f, s) for f in FAMILIES for s in STRENGTHS]
OUTCOME_SEED = 2026
GAP_SEED = 4_242                     # gap-driver latents, one stream per split
APPENDED_CARRIERS = {'universal': ['SC_universal'], 'highorder': ['SC_highorder_a', 'SC_highorder_b']}


@dataclass(frozen=True)
class SynthSpec:
    """Where a cohort's planted drivers and shortcut carriers live.

    static / interaction refs: ('glob', column) or ('node', (unit, ...), feature); a unit feature
    is read at the index (last real) step and averaged over the listed units.
    temporal: ('node', (unit, ...), feature), curvature over the last three steps.
    temporal_sign: +1 = an accelerating DECLINE raises risk; -1 = an accelerating RISE does.
    interaction_sign: +1 = risk rises with a * b; -1 = with -(a * b).
    default_signal: r used when PlantedTruth is built without a signal or a target."""
    cohort: str
    static: tuple
    interaction: tuple
    temporal: tuple
    carriers: Dict[str, List[str]] = field(default_factory=lambda: dict(APPENDED_CARRIERS))
    default_signal: float = 0.6
    temporal_sign: float = 1.0
    interaction_sign: float = 1.0


def spec_for(d: SurvData) -> SynthSpec:
    """The cohort's SynthSpec, looked up from the data's layout."""
    from .data.registry import synth_spec           # lazy: the cohort modules import this module
    return synth_spec(d.layout.cohort)


def ensure_carriers(d: SurvData, spec: SynthSpec) -> SurvData:
    """Append any carrier column the data does not have (zeros; filled per configuration)."""
    missing = [c for cols in spec.carriers.values() for c in cols if c not in d.global_names]
    return d.with_globals(missing) if missing else d


def config_id(family: str, strength: str) -> str:
    return 'clean' if family == 'clean' else f'{family}_{strength}'


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------
def synthetic_groups(groups: Dict[str, Dict], global_names: List[str], spec: SynthSpec) -> Dict[str, Dict]:
    """Real-data groups with the three carriers moved into their own groups."""
    out = groups
    for fam in ('universal', 'highorder'):
        idx = [global_names.index(c) for c in spec.carriers[fam]]
        out = move_to_new_group(out, CARRIER_GROUP[fam], globals_idx=idx)
    return move_to_new_group(out, CARRIER_GROUP['temporal'], delta_t=True)


def ref_groups(groups: Dict[str, Dict], global_names: List[str], ref: tuple, num_feats: int) -> List[str]:
    """The group(s) holding a driver input."""
    if ref[0] == 'glob':
        j = global_names.index(ref[1])
        return [next(g for g, v in groups.items() if j in v['globals'])]
    units, feat = ref[1], ref[2]
    return sorted({g for g, v in groups.items() for (r, f) in group_cells(v, num_feats)
                   if r in units and f == feat})


def driver_groups(groups: Dict[str, Dict], global_names: List[str], spec: SynthSpec,
                  num_feats: int) -> Dict[str, List[str]]:
    """Which group each driver lives in (looked up, not hard-coded)."""
    return {'static': ref_groups(groups, global_names, spec.static, num_feats),
            'interaction': [g for r in spec.interaction for g in ref_groups(groups, global_names, r, num_feats)],
            'temporal': ref_groups(groups, global_names, spec.temporal, num_feats)}


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------
def ref_value(d: SurvData, ref: tuple) -> np.ndarray:
    """Index-time value of a driver input: a global column, or a unit feature at the last real step."""
    if ref[0] == 'glob':
        return d.glob[:, d.global_index(ref[1])].astype(float)
    rows = np.arange(len(d))
    vals = np.stack([d.node[rows, u, d.vlen - 1, ref[2]] for u in ref[1]], axis=1)
    return vals.mean(axis=1).astype(float)


def raw_driver_terms(d: SurvData, spec: Optional[SynthSpec] = None) -> Dict[str, np.ndarray]:
    spec = spec or spec_for(d)
    static = ref_value(d, spec.static)
    inter = ref_value(d, spec.interaction[0]) * ref_value(d, spec.interaction[1])
    if spec.interaction_sign != 1.0:
        inter = spec.interaction_sign * inter
    units, feat = list(spec.temporal[1]), spec.temporal[2]
    # index in two steps: mixing a list and an int around a slice would move the axes
    x = d.node[:, units][..., feat].mean(axis=1).astype(float)   # [N, T]
    rows, L = np.arange(len(d)), d.vlen
    ok = L >= 3
    i1, i2, i3 = np.maximum(L - 1, 0), np.maximum(L - 2, 0), np.maximum(L - 3, 0)
    curv = (x[rows, i1] - x[rows, i2]) - (x[rows, i2] - x[rows, i3])
    temporal = np.where(ok, -curv, 0.0)            # accelerating decline -> higher risk
    if spec.temporal_sign != 1.0:
        temporal = spec.temporal_sign * temporal
    return {'static': static, 'interaction': inter, 'temporal': temporal, '_temporal_ok': ok}


def term_stats(ref: SurvData, weights: Optional[Dict[str, float]] = None,
               spec: Optional[SynthSpec] = None, extra: Optional[Dict[str, np.ndarray]] = None) -> Dict:
    """Standardisation constants from the TRAINING split (terms, then their weighted sum).
    `extra`: further per-sample driver terms of the training split (the gap-driver latent)."""
    t = {**raw_driver_terms(ref, spec), **(extra or {})}
    st = {k: (float(t[k].mean()), float(t[k].std() + 1e-8)) for k in ('static', 'interaction', *(extra or {}))}
    ok = t['_temporal_ok']
    st['temporal'] = (float(t['temporal'][ok].mean()), float(t['temporal'][ok].std() + 1e-8))
    lp = _weighted_sum(_standardise(t, st), weights)
    st['eta'] = (float(lp.mean()), float(lp.std() + 1e-8))
    return st


def _standardise(t: Dict, st: Dict) -> Dict[str, np.ndarray]:
    out = {k: (t[k] - st[k][0]) / st[k][1] for k in t if k not in ('temporal', '_temporal_ok')}
    out['temporal'] = np.where(t['_temporal_ok'], (t['temporal'] - st['temporal'][0]) / st['temporal'][1], 0.0)
    out['_temporal_ok'] = t['_temporal_ok']
    return out


def _weighted_sum(terms: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Weighted sum over every weighted driver (the three of DRIVER_WEIGHTS first, in their order)."""
    w = weights or DRIVER_WEIGHTS
    return sum(w[k] * terms[k] for k in list(DRIVER_WEIGHTS) + [k for k in w if k not in DRIVER_WEIGHTS])


def driver_terms(d: SurvData, stats: Dict, spec: Optional[SynthSpec] = None,
                 extra: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    return _standardise({**raw_driver_terms(d, spec), **(extra or {})}, stats)


def risk_index(terms: Dict[str, np.ndarray], stats: Dict, weights: Optional[Dict[str, float]] = None) -> np.ndarray:
    """eta: the weighted driver sum standardised to unit variance on train (higher = riskier)."""
    return (_weighted_sum(terms, weights) - stats['eta'][0]) / stats['eta'][1]


# ---------------------------------------------------------------------------
# Outcome simulation
# ---------------------------------------------------------------------------
def fit_lognormal(d: SurvData) -> Tuple[float, float]:
    """ML fit of log T ~ N(mu, s^2) to right-censored real event times (no covariates)."""
    from scipy.optimize import minimize
    from scipy.stats import norm
    y, ev = np.log(np.maximum(d.time, 1.0)), d.event.astype(bool)

    def nll(p):
        mu, log_s = p
        s = np.exp(log_s)
        z = (y - mu) / s
        return -(norm.logpdf(z[ev]).sum() - ev.sum() * log_s + norm.logsf(z[~ev]).sum())

    res = minimize(nll, x0=[y.mean() + 1.0, np.log(y.std() + 1e-3)], method='Nelder-Mead')
    return float(res.x[0]), float(np.exp(res.x[1]))


def censoring_times(real: SurvData, pool: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each sample keeps its REAL follow-up when it was censored; real events (whose follow-up
    beyond the event is unknown) draw a follow-up from the censored pool, conditional on
    exceeding their event time."""
    C = real.time.astype(float).copy()
    pool = np.sort(pool)
    for i in np.where(real.event == 1)[0]:
        longer = pool[pool > real.time[i]]
        C[i] = rng.choice(longer) if longer.size else pool[-1]
    return C


def simulate(eta: np.ndarray, signal: float, mu0: float, s: float, C: np.ndarray,
             eps: np.ndarray, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(event, time_bin, time) for one split; `edges` are the survival bin edges."""
    edges = np.asarray(edges, dtype=float)
    log_t = mu0 + s * (-np.sqrt(signal) * eta + np.sqrt(1.0 - signal) * eps)
    t_event = np.exp(log_t)
    event = (t_event <= C).astype(np.int64)
    time = np.maximum(np.where(event == 1, t_event, C), 1.0)
    time_bin = np.minimum(np.searchsorted(edges[1:], time, side='left'), len(edges) - 2)
    return event, time_bin.astype(np.int64), time.astype(np.float64)


def oracle_cindex(eta, event, time) -> float:
    return float(concordance_index(event, time, eta))


# ---------------------------------------------------------------------------
# Shortcut carriers
# ---------------------------------------------------------------------------
def outcome_signal(d: SurvData) -> np.ndarray:
    """Standardised early-event score: 0 if censored, larger the earlier the event."""
    horizon = d.layout.edges[-1]
    o = d.event * (1.0 - np.minimum(d.time, horizon) / horizon)
    return (o - o.mean()) / (o.std() + 1e-8)


def plant_carriers(d: SurvData, active: Optional[str], rho: float, rng: np.random.Generator,
                   spec: SynthSpec, only: Optional[List[str]] = None,
                   fixed: Optional[Dict[str, np.ndarray]] = None) -> Tuple[SurvData, Dict]:
    """Write the carriers; only `active` is correlated (rho) with the early-event score.
    `only` restricts which carriers are (re)written; the others are left untouched.
    `fixed` gives a family its latent u directly (gap-driver world: the temporal carrier holds the
    driver latent g); the random draw is still made, so the generator's stream is unchanged."""
    out = d.copy()
    z = outcome_signal(d)
    N = len(d)
    latents = {}
    for fam in (only or FAMILIES):
        r = rho if fam == active else 0.0
        u = r * z + np.sqrt(1.0 - r ** 2) * rng.standard_normal(N)
        if fixed is not None and fam in fixed:
            u = np.asarray(fixed[fam], dtype=float)
        latents[fam] = u
        if fam == 'universal':
            out.glob[:, out.global_index(spec.carriers['universal'][0])] = u
        elif fam == 'highorder':
            a = rng.standard_normal(N)
            mag = np.abs(rng.standard_normal(N))
            sa = np.where(a >= 0, 1.0, -1.0)
            b = np.where(u > 0, sa * mag, -sa * mag)          # sign(a*b) = sign(u); a, b marginally pure noise
            ca, cb = spec.carriers['highorder']
            out.glob[:, out.global_index(ca)] = a
            out.glob[:, out.global_index(cb)] = b
        else:
            T = out.delta_t.shape[1]
            real = (np.arange(T)[None, :] < out.vlen[:, None]) & (out.delta_t > 0)
            out.delta_t = np.where(real, out.delta_t * np.exp(TEMPORAL_GAMMA * u)[:, None], out.delta_t).astype(np.float32)
    return out, {'latents': latents, 'outcome_signal': z}


# ---------------------------------------------------------------------------
# Benchmark assembly
# ---------------------------------------------------------------------------
class PlantedTruth:
    """Holds the fixed synthetic outcomes and builds any shortcut configuration from them.

    signal: r in (0, 1), the share of log-time variance explained by the drivers. Give it
            directly, or give target_oracle_c to solve for it on train.
    driver_weights: override DRIVER_WEIGHTS.
    spec: the cohort's SynthSpec (default: looked up from the data's layout).
    gap_weight: w > 0 builds the gap-driver world (module docstring): a fourth true driver g in the
            step gaps with weight w; only the clean configuration exists there.
    """

    def __init__(self, real: Dict[str, SurvData], groups: Dict[str, Dict],
                 signal: Optional[float] = None, target_oracle_c: Optional[float] = None,
                 outcome_seed: int = OUTCOME_SEED, driver_weights: Optional[Dict[str, float]] = None,
                 spec: Optional[SynthSpec] = None, gap_weight: float = 0.0):
        self.spec = spec or spec_for(real['train'])
        real = {sp: ensure_carriers(d, self.spec) for sp, d in real.items()}
        self.real = real
        self.layout = real['train'].layout
        self.names = real['train'].global_names
        self.groups = synthetic_groups(groups, self.names, self.spec)
        self.driver_groups = driver_groups(self.groups, self.names, self.spec, self.layout.num_feats)
        self.weights = {**DRIVER_WEIGHTS, **(driver_weights or {})}
        self.gap_weight = float(gap_weight)
        self.gap = {}
        if self.gap_weight > 0:
            self.gap = {sp: np.random.default_rng(GAP_SEED + i).standard_normal(len(d))
                        for i, (sp, d) in enumerate(real.items())}
            self.weights['gap'] = self.gap_weight
            self.driver_groups['gap'] = [CARRIER_GROUP['temporal']]
        self.stats = term_stats(real['train'], self.weights, self.spec, extra=self._extra('train'))
        self.mu0, self.s = fit_lognormal(real['train'])
        pool = real['train'].time[real['train'].event == 0]
        rng = np.random.default_rng(outcome_seed)
        self.C = {sp: censoring_times(d, pool, rng) for sp, d in real.items()}
        self.eps = {sp: np.random.default_rng(outcome_seed + i + 1).standard_normal(len(d))
                    for i, (sp, d) in enumerate(real.items())}
        self.terms = {sp: driver_terms(d, self.stats, self.spec, extra=self._extra(sp)) for sp, d in real.items()}
        self.eta = {sp: risk_index(t, self.stats, self.weights) for sp, t in self.terms.items()}
        if signal is None:
            signal = self.spec.default_signal if target_oracle_c is None else self._solve_signal(target_oracle_c)
        self.signal = float(signal)
        self.outcomes = {sp: simulate(self.eta[sp], self.signal, self.mu0, self.s, self.C[sp], self.eps[sp],
                                      self.layout.edges)
                         for sp in real}

    def _extra(self, split: str) -> Optional[Dict[str, np.ndarray]]:
        return {'gap': self.gap[split]} if self.gap else None

    @property
    def world(self) -> str:
        """'main', or the gap-driver world's name (also its configuration id)."""
        return f'gap_w{self.gap_weight:g}' if self.gap else 'main'

    def _solve_signal(self, target: float, iters: int = 30) -> float:
        lo, hi = 1e-4, 0.9999
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            ev, _, td = simulate(self.eta['train'], mid, self.mu0, self.s, self.C['train'], self.eps['train'],
                                 self.layout.edges)
            lo, hi = (mid, hi) if oracle_cindex(self.eta['train'], ev, td) < target else (lo, mid)
        return 0.5 * (lo + hi)

    def base(self, split: str) -> SurvData:
        ev, tb, td = self.outcomes[split]
        return self.real[split].with_outcomes(ev, tb, td, name=f'synth/{split}')

    def truth(self, split: str = 'test', proxy_threshold: Optional[float] = None) -> Dict:
        """Per-sample true contribution of every group: |weight * standardised term|
        (the interaction's contribution is split equally between its two groups).

        With `proxy_threshold`, also returns 'credit' [N, G] (bool): the strict answer key PLUS
        every group holding a near-copy of a static or interaction driver input (proxy_groups).
        Occluding such a group removes the driver's information just as occluding the driver's
        own group does, so a model that relies on it is not wrong."""
        t, names = self.terms[split], list(self.groups)
        contrib = np.zeros((len(self.real[split]), len(names)))
        for drv, gs in self.driver_groups.items():
            share = np.abs(self.weights[drv] * t[drv]) / len(gs)
            for g in gs:
                contrib[:, names.index(g)] += share
        out = {'contrib': contrib, 'groups': names, 'eta': self.eta[split],
               'driver_groups': self.driver_groups, 'temporal_ok': t['_temporal_ok']}
        if proxy_threshold is not None:
            proxies = self.proxy_groups(proxy_threshold)
            credit = contrib > 0
            for drv, gs in proxies.items():
                active = np.abs(t[drv]) > 0
                for g in gs:
                    credit[active, names.index(g)] = True
            out.update({'credit': credit, 'proxy_groups': proxies, 'proxy_threshold': proxy_threshold})
        return out

    def proxy_groups(self, threshold: float = 0.8) -> Dict[str, List[str]]:
        """Groups (other than a driver's own) containing an index-step input whose |correlation|
        with one of that driver's input columns exceeds `threshold` on the training split.

        Only the static and interaction drivers are single measurements with possible near-copies.
        The temporal driver is a curvature over three steps and has no index-step copy."""
        tr = self.real['train']
        X = tr.static_features().astype(float)                       # [N, U*F + G]
        n_node = X.shape[1] - tr.num_global
        F = tr.node.shape[-1]
        col_group = np.empty(X.shape[1], dtype=object)
        for g, v in self.groups.items():
            for (r, f) in group_cells(v, F):
                col_group[r * F + f] = g
            for j in v['globals']:
                col_group[n_node + j] = g

        def ref_cols(ref):
            if ref[0] == 'glob':
                return [n_node + tr.global_index(ref[1])]
            return [u * F + ref[2] for u in ref[1]]

        sd = X.std(axis=0)
        Xs = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        out = {}
        for drv in ('static', 'interaction'):
            refs = [self.spec.static] if drv == 'static' else list(self.spec.interaction)
            own = set(self.driver_groups[drv])
            found = set()
            for j in [c for ref in refs for c in ref_cols(ref)]:
                r = (Xs * Xs[:, [j]]).mean(axis=0)                   # correlation with every column
                r[sd == 0] = 0.0
                for k in np.where(np.abs(r) > threshold)[0]:
                    if col_group[k] not in own and not str(col_group[k]).startswith('shortcut_'):
                        found.add(col_group[k])
            out[drv] = sorted(found)
        return out

    def meta(self, family: str, strength: str) -> Dict:
        """Configuration metadata without regenerating the data."""
        active = None if family == 'clean' else family
        return {'config': self.world if self.gap else config_id(family, strength), 'family': family,
                'strength': strength,
                'rho': 0.0 if active is None else STRENGTHS[strength],
                'active_group': CARRIER_GROUP.get(active), 'signal': self.signal,
                'driver_weights': dict(self.weights), 'cohort': self.layout.cohort, 'world': self.world}

    def make(self, family: str, strength: str, seed: int = 0) -> Dict:
        """One benchmark configuration: train / val / test_iid / test_shift + truth."""
        if self.gap and family != 'clean':
            raise ValueError('the gap-driver world has only the clean configuration')
        active = None if family == 'clean' else family
        rho = 0.0 if active is None else STRENGTHS[strength]
        rng = np.random.default_rng(10_000 + seed + 97 * (FAMILIES.index(family) + 1 if active else 0)
                                    + 13 * (list(STRENGTHS).index(strength) if active else 0))
        out, info = {}, {}
        cid = self.world if self.gap else config_id(family, strength)
        for split in ('train', 'val', 'test'):
            fixed = {'temporal': self.gap[split]} if self.gap else None
            d, lat = plant_carriers(self.base(split), active, rho, rng, spec=self.spec, fixed=fixed)
            key = 'test_iid' if split == 'test' else split
            d.name = f'{cid}/{key}'
            out[key], info[key] = d, lat
        # Shifted test = the iid test with ONLY the active carrier redrawn independently of the
        # outcome; everything else (including the inactive noise carriers) is identical, so any
        # iid-minus-shift drop is attributable to the shortcut alone. The temporal carrier MULTIPLIES
        # the gaps, so it is redrawn from the unstretched gaps (drawing it on top of the iid gaps would
        # leave the outcome-correlated stretch in place). In the gap-driver world the shifted test
        # redraws the gaps the same way: the driver's information is removed, the outcome is unchanged.
        moved = 'temporal' if self.gap else active
        if moved is None:
            shift, lat = out['test_iid'].copy(), info['test_iid']
        else:
            src = out['test_iid']
            if moved == 'temporal':
                src = src.copy()
                src.delta_t = self.base('test').delta_t.copy()
            shift, lat = plant_carriers(src, moved, 0.0, rng, spec=self.spec, only=[moved])
            lat = {'latents': {**info['test_iid']['latents'], **lat['latents']},
                   'outcome_signal': lat['outcome_signal']}
        shift.name = f'{cid}/test_shift'
        out['test_shift'], info['test_shift'] = shift, lat
        out['truth'] = self.truth('test')
        out['meta'] = {**self.meta(family, strength),
                       'carrier_outcome_corr': {k: _carrier_corr(v, moved) for k, v in info.items()}}
        return out

    def sanity(self) -> Dict:
        """Aggregate checks of the synthetic outcomes against the real ones, per split."""
        rep = {'signal': self.signal, 'lognormal_mu0': self.mu0, 'lognormal_s': self.s}
        K = self.layout.num_bins
        for sp in self.real:
            ev, tb, td = self.outcomes[sp]
            r = self.real[sp]
            rep[sp] = {'oracle_c': oracle_cindex(self.eta[sp], ev, td), 'event_rate': float(ev.mean()),
                       'events_per_bin': np.bincount(tb[ev == 1], minlength=K).tolist(),
                       'real_event_rate': float(r.event.mean()),
                       'real_events_per_bin': np.bincount(r.time_bin[r.event == 1], minlength=K).tolist(),
                       'temporal_driver_coverage': float(self.terms[sp]['_temporal_ok'].mean())}
        return rep


def calibrate_signal_to_model(real: Dict[str, SurvData], groups: Dict[str, Dict], target_c: float = 0.76,
                              model: str = 'xgb', lo: float = 0.05, hi: float = 0.95, iters: int = 7,
                              seed: int = 0, verbose: bool = True, spec: Optional[SynthSpec] = None,
                              model_kw: Optional[Dict] = None) -> float:
    """Bisection on the signal r so that `model` (XGBoost: fast) reaches `target_c` on the clean
    configuration's iid test split: the benchmark is as hard as the real task."""
    from .models.zoo import make_model
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        b = PlantedTruth(real, groups, signal=mid, spec=spec).make('clean', 'none')
        c = make_model(model, **(model_kw or {})).fit(b['train'], b['val'], seed=seed).evaluate(b['test_iid'])['cindex']
        if verbose:
            print(f"    signal {mid:.3f}: {model} clean test C {c:.4f}")
        lo, hi = (mid, hi) if c < target_c else (lo, mid)
    return 0.5 * (lo + hi)


def _carrier_corr(lat: Dict, active: Optional[str]) -> Optional[float]:
    if active is None:
        return None
    return float(np.corrcoef(lat['latents'][active], lat['outcome_signal'])[0, 1])
