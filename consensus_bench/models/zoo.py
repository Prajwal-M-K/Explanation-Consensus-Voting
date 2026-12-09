"""The model zoo behind one common interface.

Every model exposes the same calls, so attribution and consensus code never needs to know which
architecture it is talking to:

    model.fit(train: SurvData, val: SurvData, seed) -> model
    model.predict_hazards(data) -> [N, K] per-bin hazards in (0, 1)   (K = data.layout.num_bins)
    model.predict_risk_at(data, bin_idx) -> [N] P(event by the end of bin); default bin = the
                                            cohort's risk horizon (data.layout.horizon_bin)
    model.evaluate(data) -> dict with event, time, patient_id, hazards, survival_probs, risk, cindex

The number of units, features, bins and the unit types come from `data.layout`, so the same
members run on every cohort.

Members
    additive     penalised piecewise-linear additive hazard model   (static, no interactions)
    rsf          random survival forest                             (static, interactions)
    xgb          XGBoost accelerated failure time                   (static, interactions)
    mamba        selective state-space encoder per unit (ttg.py)    (sequence)
    transformer  causal transformer encoder per unit (ttg.py)       (sequence)
    neural_ode   ODE-RNN per unit (ode.py)                          (sequence)

Static members see only the index step (U x F unit features + globals), so they cannot read
anything that lives in the history or the step spacing. Sequence members see the full history
window and delta_t. The additive member cannot represent feature interactions. These two facts
define the architecture-specificity gradient of the planted-truth benchmark.

Deep members train with Adam (lr 3e-4, weight decay 1e-4, batch 32, at most 60 epochs) and early
stopping on the validation C-index (patience 10) with best-epoch restoration, unless the cohort
overrides these (data/<cohort>.py, MODEL_SETTINGS). Each unit gets a learned identity vector
(UNIT_EMBEDDING_DIM) and its own readout slots (UNIT_READOUT_DIM), so the models can tell units
of the same type apart. DEEP_ARCH_VERSION tags saved runs with this architecture.
"""

import random
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.survdata import Layout, SurvData, baseline_hazards
from ..survival import concordance_index, discrete_time_nll, risk_score_from_survival

STATIC, SEQUENCE = 'static', 'sequence'
ZOO_NAMES = ['additive', 'rsf', 'xgb', 'mamba', 'transformer', 'neural_ode']
MODEL_FAMILY = {'additive': STATIC, 'rsf': STATIC, 'xgb': STATIC,
                'mamba': SEQUENCE, 'transformer': SEQUENCE, 'neural_ode': SEQUENCE}
CAN_INTERACT = {'additive': False, 'rsf': True, 'xgb': True,
                'mamba': True, 'transformer': True, 'neural_ode': True}


def default_device() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hazards_from_survival(S: np.ndarray) -> np.ndarray:
    """Per-bin hazards from survival at bin right edges: h_k = 1 - S_k / S_{k-1}."""
    S = np.clip(S, 1e-8, 1.0)
    prev = np.concatenate([np.ones((S.shape[0], 1)), S[:, :-1]], axis=1)
    return np.clip(1.0 - S / prev, 1e-6, 1.0 - 1e-6)


def evaluate_hazards(hazards: np.ndarray, data: SurvData) -> Dict:
    """Evaluation dict: labels, hazards, survival curves, risk score and C-index."""
    surv = np.cumprod(1.0 - hazards, axis=1)
    risk = risk_score_from_survival(surv)
    ev = data.eval_template()
    ev.update({'survival_probs': surv, 'risk': risk, 'hazards': hazards,
               'cindex': float(concordance_index(ev['event'], ev['time'], risk))})
    return ev


class ZooModel:
    name = 'base'

    def __init__(self, device: Optional[str] = None):
        self.device = device or default_device()
        self.family = MODEL_FAMILY.get(self.name, STATIC)
        self.fit_info: Dict = {}

    def fit(self, train: SurvData, val: SurvData, seed: int = 0) -> 'ZooModel':
        raise NotImplementedError

    def predict_hazards(self, data: SurvData) -> np.ndarray:
        raise NotImplementedError

    def predict_survival(self, data: SurvData) -> np.ndarray:
        return np.cumprod(1.0 - self.predict_hazards(data), axis=1)

    def predict_risk_at(self, data: SurvData, bin_idx: Optional[int] = None) -> np.ndarray:
        if bin_idx is None:
            bin_idx = data.layout.horizon_bin
        return 1.0 - self.predict_survival(data)[:, bin_idx]

    def evaluate(self, data: SurvData) -> Dict:
        return evaluate_hazards(self.predict_hazards(data), data)


# ===========================================================================
# Deep members
# ===========================================================================
DEEP_ARCH_VERSION = 3           # stored with every deep run
UNIT_EMBEDDING_DIM = 8          # fixed for every cohort, not tuned
UNIT_READOUT_DIM = 8            # fixed for every cohort, not tuned


def _net_builder(name: str) -> Callable[[int, Layout], nn.Module]:
    if name in ('mamba', 'transformer'):
        from .ttg import TTGHazardNet
        return lambda G, L: TTGHazardNet(G, temporal=name, layout=L, unit_dim=UNIT_EMBEDDING_DIM,
                                         readout_dim=UNIT_READOUT_DIM)
    if name == 'neural_ode':
        from .ode import ODEHazardNet
        return lambda G, L: ODEHazardNet(G, node_feats=L.num_feats, num_bins=L.num_bins, max_gap=L.max_gap,
                                         node_types=L.unit_types, num_node_types=L.num_unit_types,
                                         unit_embedding_dim=UNIT_EMBEDDING_DIM,
                                         unit_readout_dim=UNIT_READOUT_DIM)
    raise ValueError(name)


def train_hazard_net(net: nn.Module, train: SurvData, val: SurvData, seed: int, device: str,
                     max_epochs: int = 60, patience: int = 10, lr: float = 3e-4, wd: float = 1e-4,
                     batch_size: int = 32, min_delta: float = 1e-4, grad_clip: Optional[float] = None,
                     verbose: bool = False) -> Dict:
    """Discrete-time NLL training with early stopping on validation C-index."""
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loader = train.loader(batch_size=batch_size, shuffle=True, seed=seed)
    best_c, best_state, bad, history = -np.inf, None, 0, []
    for epoch in range(max_epochs):
        net.train()
        total, n = 0.0, 0
        for b in loader:
            opt.zero_grad()
            logits = net(b['node_features'].to(device), b['global_features'].to(device),
                         b['delta_t'].to(device), b['visit_length'].to(device))
            loss = discrete_time_nll(logits, b['event'].to(device), b['time_bin'].to(device))
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            total += loss.item() * len(b['event'])
            n += len(b['event'])
        val_c = evaluate_hazards(predict_net(net, val, device), val)['cindex']
        history.append((epoch + 1, total / max(n, 1), val_c))
        if verbose:
            print(f"    epoch {epoch + 1:3d} | loss {total / max(n, 1):.4f} | val C {val_c:.4f}")
        if val_c > best_c + min_delta:
            best_c, bad = val_c, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return {'best_val_cindex': float(best_c), 'epochs_run': len(history),
            'best_epoch': int(np.argmax([h[2] for h in history]) + 1) if history else 0,
            'history': history}


@torch.no_grad()
def predict_net(net: nn.Module, data: SurvData, device: str, batch_size: int = 64) -> np.ndarray:
    net.eval()
    out = []
    for b in data.loader(batch_size=batch_size):
        logits = net(b['node_features'].to(device), b['global_features'].to(device),
                     b['delta_t'].to(device), b['visit_length'].to(device))
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0)


class DeepZooModel(ZooModel):
    TRAIN_KW = {'mamba': {}, 'transformer': {}, 'neural_ode': {'grad_clip': 1.0}}

    def __init__(self, name: str, device: Optional[str] = None, **train_kw):
        self.name = name
        super().__init__(device)
        self.train_kw = {**self.TRAIN_KW.get(name, {}), **train_kw}
        self.net: Optional[nn.Module] = None
        self.num_global: Optional[int] = None
        self.layout: Optional[Layout] = None
        self.arch = DEEP_ARCH_VERSION

    def build(self, num_global: int, layout: Layout) -> nn.Module:
        self.num_global = num_global
        self.layout = layout
        self.net = _net_builder(self.name)(num_global, layout)
        return self.net

    def fit(self, train, val, seed=0, verbose=False):
        set_seed(seed)                            # seeds the weight initialisation too
        self.build(train.num_global, train.layout)
        self.fit_info = train_hazard_net(self.net, train, val, seed, self.device,
                                         verbose=verbose, **self.train_kw)
        return self

    def predict_hazards(self, data):
        return predict_net(self.net, data, self.device)

    # persistence (deep members are small)
    def save(self, path: str) -> None:
        torch.save({'name': self.name, 'num_global': self.num_global, 'train_kw': self.train_kw,
                    'layout': self.layout.to_json(), 'arch': self.arch,
                    'state_dict': {k: v.cpu() for k, v in self.net.state_dict().items()},
                    'fit_info': self.fit_info}, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> 'DeepZooModel':
        ck = torch.load(path, map_location='cpu', weights_only=False)
        m = cls(ck['name'], device=device, **ck.get('train_kw', {}))
        if ck.get('arch') != DEEP_ARCH_VERSION:
            raise ValueError(f"{path}: architecture version {ck.get('arch')}, expected {DEEP_ARCH_VERSION}")
        m.build(ck['num_global'], Layout.from_json(ck['layout']))
        m.net.load_state_dict(ck['state_dict'])
        m.net.to(m.device)
        m.fit_info = ck.get('fit_info', {})
        return m


# ===========================================================================
# Static members (index step only)
# ===========================================================================
class _StaticZooModel(ZooModel):
    def _fit_scaler(self, train: SurvData):
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler().fit(train.static_features())

    def _X(self, data: SurvData) -> np.ndarray:
        return self.scaler.transform(data.static_features()).astype(np.float32)

    @staticmethod
    def _y(data: SurvData):
        y = np.zeros(len(data), dtype=[('event', '?'), ('time', '<f8')])
        y['event'] = data.event.astype(bool)
        y['time'] = data.time
        return y


class RSFZooModel(_StaticZooModel):
    name = 'rsf'

    def __init__(self, device=None, n_estimators: int = 300, min_samples_split: int = 10,
                 min_samples_leaf: int = 15, n_jobs: int = -1, time_resolution: Optional[float] = None):
        """time_resolution: if set, event/censoring times are rounded UP to this grid before fitting.
        A survival forest stores one curve value per distinct training time in every node, so
        continuous synthetic times with many events (drought benchmark: ~15,000) need ~1 GB per
        tree. The forest is only read at the bin edges, so rounding up to a grid that contains the
        edges (e.g. whole weeks) leaves the 'event by edge' status of every sample unchanged."""
        super().__init__(device)
        self.time_resolution = time_resolution
        self.params = dict(n_estimators=n_estimators, min_samples_split=min_samples_split,
                           min_samples_leaf=min_samples_leaf, max_features='sqrt', n_jobs=n_jobs)

    def fit(self, train, val, seed=0, verbose=False):
        from sksurv.ensemble import RandomSurvivalForest
        self._fit_scaler(train)
        y = self._y(train)
        if self.time_resolution:
            y['time'] = np.ceil(y['time'] / self.time_resolution - 1e-9) * self.time_resolution
        self.model = RandomSurvivalForest(random_state=seed, **self.params)
        self.model.fit(self._X(train), y)
        self.fit_info = {'val_cindex': self.evaluate(val)['cindex']}
        return self

    def predict_hazards(self, data):
        S_grid = self.model.predict_survival_function(self._X(data), return_array=True)
        times = self.model.unique_times_
        S = np.ones((len(data), data.layout.num_bins))
        for k, t in enumerate(data.layout.edges[1:]):
            j = np.searchsorted(times, t, side='right') - 1
            if j >= 0:
                S[:, k] = S_grid[:, j]
        return hazards_from_survival(S)


class XGBZooModel(_StaticZooModel):
    name = 'xgb'

    def __init__(self, device=None, sigma: float = 1.2, max_rounds: int = 1000,
                 early_stopping: int = 50, **params):
        super().__init__(device)
        self.sigma = sigma
        self.max_rounds = max_rounds
        self.early_stopping = early_stopping
        self.params = {'objective': 'survival:aft', 'eval_metric': 'aft-nloglik',
                       'aft_loss_distribution': 'normal', 'aft_loss_distribution_scale': sigma,
                       'tree_method': 'hist', 'learning_rate': 0.05, 'max_depth': 4,
                       # row/column subsampling: standard regularisation, and it makes the seed
                       # matter (without it every seed gives an identical booster)
                       'subsample': 0.8, 'colsample_bytree': 0.8, **params}

    def _dmatrix(self, data, labels: bool):
        import xgboost as xgb
        d = xgb.DMatrix(self._X(data))
        if labels:
            d.set_float_info('label_lower_bound', data.time)
            d.set_float_info('label_upper_bound', np.where(data.event == 1, data.time, np.inf))
        return d

    def fit(self, train, val, seed=0, verbose=False):
        import xgboost as xgb
        self._fit_scaler(train)
        dtr, dva = self._dmatrix(train, True), self._dmatrix(val, True)
        self.model = xgb.train({**self.params, 'seed': seed}, dtr, num_boost_round=self.max_rounds,
                               evals=[(dva, 'val')], early_stopping_rounds=self.early_stopping,
                               verbose_eval=False)
        self.fit_info = {'best_iteration': int(self.model.best_iteration),
                         'val_cindex': self.evaluate(val)['cindex']}
        return self

    def predict_hazards(self, data):
        from scipy.stats import norm
        mu = self.model.predict(self._dmatrix(data, False), output_margin=True,
                                iteration_range=(0, self.model.best_iteration + 1))   # log time
        z = (np.log(data.layout.edges[1:])[None, :] - mu[:, None]) / self.sigma
        return hazards_from_survival(norm.sf(z))


class AdditiveHazardNet(nn.Module):
    """logit h_k(x) = alpha_k + sum_j [ b_j x_j + sum_m c_jm (x_j - q_jm)_+ ]  (no interactions)."""

    def __init__(self, knots: torch.Tensor, alpha0: torch.Tensor):
        super().__init__()
        D, K = knots.shape
        self.register_buffer('knots', knots)
        self.linear = nn.Parameter(torch.zeros(D))
        self.hinge = nn.Parameter(torch.zeros(D, K))
        self.alpha = nn.Parameter(alpha0.clone())

    def shape_terms(self, X: torch.Tensor) -> torch.Tensor:
        """Per-feature contributions f_j(x_j): [N, D]. Summing them gives the log-odds shift."""
        return X * self.linear + (F.relu(X.unsqueeze(-1) - self.knots) * self.hinge).sum(-1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.alpha.unsqueeze(0) + self.shape_terms(X).sum(-1, keepdim=True)

    def penalty(self) -> torch.Tensor:
        return self.linear.pow(2).sum() + self.hinge.pow(2).sum()


class AdditiveZooModel(_StaticZooModel):
    """Penalised piecewise-linear additive discrete-time hazard model.

    Each input gets a linear term plus hinge terms at training-set quantile knots,
    i.e. a free-form 1-D shape per feature. A ridge penalty on the hinge weights
    penalises changes of slope, which is what makes the fitted shapes smooth.
    The penalty strength is chosen on validation C-index. Because the predictor is
    a sum of one-feature functions, the model cannot represent interactions.
    """
    name = 'additive'

    # grid extends past 0.1 because on the real data the validation optimum sat at the old upper end
    def __init__(self, device=None, quantiles=(0.2, 0.4, 0.6, 0.8), lambdas=(1e-2, 1e-1, 3e-1, 1.0),
                 lr: float = 1e-2, max_steps: int = 2000, eval_every: int = 20, patience: int = 10,
                 clip: float = 5.0):
        super().__init__(device)
        self.quantiles, self.lambdas = quantiles, lambdas
        self.lr, self.max_steps, self.eval_every, self.patience, self.clip = lr, max_steps, eval_every, patience, clip

    def _Xt(self, data):
        return torch.from_numpy(np.clip(self._X(data), -self.clip, self.clip)).to(self.device)

    def fit(self, train, val, seed=0, verbose=False):
        self._fit_scaler(train)
        Xtr, Xva = self._Xt(train), self._Xt(val)
        knots = torch.quantile(Xtr, torch.tensor(self.quantiles, device=self.device), dim=0).T.contiguous()
        h0 = np.clip(baseline_hazards(train), 1e-3, 0.999)
        alpha0 = torch.tensor(np.log(h0 / (1 - h0)), dtype=torch.float32, device=self.device)
        ev = torch.from_numpy(train.event).to(self.device)
        tb = torch.from_numpy(train.time_bin).to(self.device)
        best = (-np.inf, None, None)
        for lam in self.lambdas:
            set_seed(seed)
            net = AdditiveHazardNet(knots, alpha0).to(self.device)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr)
            best_c, best_state, bad = -np.inf, None, 0
            for step in range(1, self.max_steps + 1):
                opt.zero_grad()
                loss = discrete_time_nll(net(Xtr), ev, tb) + lam * net.penalty()
                loss.backward()
                opt.step()
                if step % self.eval_every == 0:
                    c = self._val_c(net, Xva, val)
                    if c > best_c + 1e-4:
                        best_c, bad = c, 0
                        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= self.patience:
                            break
            if verbose:
                print(f"    additive lambda={lam:g}: val C {best_c:.4f}")
            if best_c > best[0]:
                best = (best_c, lam, best_state)
        self.net = AdditiveHazardNet(knots, alpha0).to(self.device)
        self.net.load_state_dict(best[2])
        self.fit_info = {'val_cindex': float(best[0]), 'lambda': best[1]}
        return self

    @torch.no_grad()
    def _val_c(self, net, X, data):
        h = torch.sigmoid(net(X)).cpu().numpy()
        return evaluate_hazards(h, data)['cindex']

    @torch.no_grad()
    def predict_hazards(self, data):
        self.net.eval()
        return torch.sigmoid(self.net(self._Xt(data))).cpu().numpy()


# ===========================================================================
def make_model(name: str, device: Optional[str] = None, **kw) -> ZooModel:
    if name in ('mamba', 'transformer', 'neural_ode'):
        return DeepZooModel(name, device=device, **kw)
    if name == 'rsf':
        return RSFZooModel(device=device, **kw)
    if name == 'xgb':
        return XGBZooModel(device=device, **kw)
    if name == 'additive':
        return AdditiveZooModel(device=device, **kw)
    raise ValueError(f"Unknown zoo member {name!r}; choose from {ZOO_NAMES}")


def seed_ensemble(evals: List[Dict]) -> Dict:
    """Average per-seed hazards into one ensemble evaluation dict (rows must be aligned)."""
    ref = evals[0]
    for e in evals[1:]:
        if not np.array_equal(e['patient_id'], ref['patient_id']):
            raise ValueError("Seed runs were evaluated on differently ordered data.")
    hz = np.mean([e['hazards'] for e in evals], axis=0)
    out = {k: ref[k] for k in ('event', 'time', 'patient_id')}
    surv = np.cumprod(1.0 - hz, axis=1)
    risk = risk_score_from_survival(surv)
    out.update({'hazards': hz, 'survival_probs': surv, 'risk': risk,
                'cindex': float(concordance_index(out['event'], out['time'], risk))})
    return out
