"""Model-agnostic group attribution and agreement statistics.

One attributor, applied identically to every zoo member as a black box, so any
disagreement is disagreement between MODELS and not between explainers:

    attr[i, g] = risk_full[i] - risk_with_group_g_occluded[i]

where risk = predicted probability of the event by the cohort's risk horizon
(1 - S(horizon); 36 months for ADNI, 24 hours for sepsis, 13 weeks for drought),
and occluding a group sets all of its inputs (its unit features, or the listed
'feats' of its units, and its global columns) to the training mean (0 after
standardisation) at every step. Occluding the step-timing channel replaces the
real gaps with a fixed mean gap. Positive attr = the group raises this sample's
predicted risk.

Agreement statistics
    per-patient cross-architecture agreement : mean pairwise Spearman of |attr| across models
    R(x) (HCDE, arXiv 2603.15821)           : mean pairwise Spearman of the SIGNED
                                               attributions across prediction-equivalent
                                               models (the paper uses SHAP; we use the same
                                               occlusion attributor as everything else)
    cross-seed agreement (noise floor)       : the same statistic across seeds of ONE model
    permutation null                         : group labels shuffled independently per model
    top-k Jaccard                            : overlap of each model's top-k groups
Consensus importance = mean over models of rank-normalised |attr| (scale-free,
so no single model's attribution scale dominates).
"""

from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import rankdata

from .data.survdata import SurvData

ATTR_FLOOR = 1e-9          # |attr| below this is numerical noise (risk is a probability)


# ---------------------------------------------------------------------------
# Occlusion attribution
# ---------------------------------------------------------------------------
def mean_gap(data: SurvData) -> float:
    """Mean real gap between steps (delta_t units): the fill value when occluding step timing."""
    T = data.delta_t.shape[1]
    real = (np.arange(T)[None, :] < data.vlen[:, None]) & (data.delta_t > 0)
    return float(data.delta_t[real].mean()) if real.any() else 0.0


def occlude(data: SurvData, group: Dict, dt_fill: Optional[float] = None) -> SurvData:
    out = data.copy()
    if group.get('nodes'):
        if 'feats' in group:
            out.node[np.ix_(np.arange(len(out)), group['nodes'], np.arange(out.node.shape[2]),
                            group['feats'])] = 0.0
        else:
            out.node[:, group['nodes'], :, :] = 0.0
    if group.get('globals'):
        out.glob[:, group['globals']] = 0.0
    if group.get('delta_t'):
        T = out.delta_t.shape[1]
        real = (np.arange(T)[None, :] < out.vlen[:, None]) & (out.delta_t > 0)
        out.delta_t[real] = mean_gap(data) if dt_fill is None else dt_fill
    return out


def group_attribution(model, data: SurvData, groups: Dict[str, Dict], bin_idx: Optional[int] = None,
                      dt_fill: Optional[float] = None) -> Dict:
    """Occlusion attribution of every group for every sample: {'attr': [N, G], 'groups', 'risk'}."""
    if bin_idx is None:
        bin_idx = data.layout.horizon_bin
    names = list(groups)
    base = model.predict_risk_at(data, bin_idx)
    attr = np.zeros((len(data), len(names)), dtype=np.float64)
    for g, name in enumerate(names):
        attr[:, g] = base - model.predict_risk_at(occlude(data, groups[name], dt_fill), bin_idx)
    # Parallel tree averaging (RSF, n_jobs=-1) is not bitwise reproducible: re-predicting the same
    # input differs by ~1e-16. Left in, that noise would give an arbitrary ORDER to groups a model
    # does not use at all (e.g. visit timing for static members), so floor it to an exact tie.
    attr[np.abs(attr) < ATTR_FLOOR] = 0.0
    return {'attr': attr, 'groups': names, 'risk': base}


# ---------------------------------------------------------------------------
# Row-wise rank statistics
# ---------------------------------------------------------------------------
def rowwise_spearman(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Spearman correlation between A[i] and B[i] for every row; NaN if a row is constant."""
    ra = rankdata(A, axis=1)
    rb = rankdata(B, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def pairwise_agreement(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Per-row mean pairwise Spearman across a list of [N, G] matrices."""
    if len(mats) < 2:
        return np.full(mats[0].shape[0], np.nan)
    rhos = np.stack([rowwise_spearman(a, b) for a, b in combinations(mats, 2)])
    with np.errstate(invalid='ignore'):
        return np.nanmean(rhos, axis=0)


def rank_normalize(imp: np.ndarray) -> np.ndarray:
    """Per-row ranks scaled to (0, 1]; 1 = most important group."""
    return rankdata(imp, axis=1) / imp.shape[1]


def topk_sets(imp: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-imp, axis=1)[:, :k]


def topk_jaccard(mats: Sequence[np.ndarray], k: int = 3) -> np.ndarray:
    tops = [topk_sets(m, k) for m in mats]
    out = []
    for i in range(tops[0].shape[0]):
        js = [len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in combinations(tops, 2)]
        out.append(np.mean(js))
    return np.asarray(out)


# ---------------------------------------------------------------------------
# Consensus and agreement statistics
# ---------------------------------------------------------------------------
def seed_mean(attr_seeds: np.ndarray) -> np.ndarray:
    """[S, N, G] -> [N, G]: average the SIGNED attribution over seeds."""
    return np.asarray(attr_seeds).mean(axis=0)


def consensus_importance(imps: Dict[str, np.ndarray], exclude: Optional[str] = None,
                         families: Optional[Dict[str, str]] = None) -> np.ndarray:
    """Mean rank-normalised importance across models (optionally leaving one out).

    With `families` ({model: family}), models are first averaged within their family and the
    families are then averaged, so a block of similar models counts once, not once per member."""
    ranks = {m: rank_normalize(v) for m, v in imps.items() if m != exclude}
    if not families:
        return np.mean(list(ranks.values()), axis=0)
    by_fam: Dict[str, List[np.ndarray]] = {}
    for m, r in ranks.items():
        by_fam.setdefault(families[m], []).append(r)
    return np.mean([np.mean(v, axis=0) for v in by_fam.values()], axis=0)


def cross_architecture_agreement(attr: Dict[str, np.ndarray]) -> np.ndarray:
    """Per-patient mean pairwise Spearman of |attr| across models (seed-averaged inputs)."""
    return pairwise_agreement([np.abs(v) for v in attr.values()])


def rx_score(attr: Dict[str, np.ndarray], risk: Optional[Dict[str, np.ndarray]] = None,
             tol: Optional[float] = None) -> np.ndarray:
    """HCDE R(x): mean pairwise Spearman of signed attributions across prediction-equivalent models.

    If `risk` ({model: [N] risk}) and `tol` are given, a model enters patient i's
    average only if its risk is within `tol` of the median risk across models for
    that patient (the paper's 'prediction-equivalent' condition, adapted to a
    continuous risk). Without them every zoo member counts, which is appropriate
    once the zoo has been restricted to the accuracy band.
    """
    names = list(attr)
    N = next(iter(attr.values())).shape[0]
    if risk is None or tol is None:
        return pairwise_agreement([attr[m] for m in names])
    R = np.stack([risk[m] for m in names])                        # [M, N]
    ok = np.abs(R - np.median(R, axis=0, keepdims=True)) <= tol    # [M, N]
    out = np.full(N, np.nan)
    pair_rho = {(a, b): rowwise_spearman(attr[names[a]], attr[names[b]])
                for a, b in combinations(range(len(names)), 2)}
    for i in range(N):
        vals = [pair_rho[(a, b)][i] for (a, b) in pair_rho if ok[a, i] and ok[b, i]]
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            out[i] = np.mean(vals)
    return out


def cross_seed_agreement(attr_seeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """{model: [S, N, G]} -> {model: [N]} mean pairwise Spearman of |attr| across that model's seeds.

    Models whose seeds give identical attributions (deterministic training, e.g. the additive
    member) are skipped: their 'agreement' of 1.0 says nothing about noise and would inflate the floor.
    """
    out = {}
    for m, v in attr_seeds.items():
        if len(v) > 1 and not all(np.array_equal(v[0], s) for s in v[1:]):
            out[m] = pairwise_agreement([np.abs(s) for s in v])
    return out


def permutation_null(attr: Dict[str, np.ndarray], n_perm: int = 200, seed: int = 0) -> np.ndarray:
    """Distribution of the mean cross-architecture agreement when every model's group labels
    are shuffled independently per patient (what agreement looks like by chance)."""
    rng = np.random.default_rng(seed)
    mats = [np.abs(v) for v in attr.values()]
    N, G = mats[0].shape
    out = np.empty(n_perm)
    for p in range(n_perm):
        shuffled = [np.take_along_axis(m, rng.permuted(np.tile(np.arange(G), (N, 1)), axis=1), axis=1)
                    for m in mats]
        out[p] = np.nanmean(pairwise_agreement(shuffled))
    return out


def patient_bootstrap_mean(values: np.ndarray, patient_id: np.ndarray, n_boot: int = 2000,
                           seed: int = 0) -> Dict:
    """Mean of a per-sample statistic with a patient-clustered bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(values)
    v, pid = values[ok], np.asarray(patient_id)[ok]
    uniq = np.unique(pid)
    idx = {p: np.where(pid == p)[0] for p in uniq}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        rows = np.concatenate([idx[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
        boots[b] = v[rows].mean()
    return {'mean': float(v.mean()), 'ci95': (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
            'n': int(ok.sum())}
