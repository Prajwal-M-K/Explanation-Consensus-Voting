"""Discrete-time survival: the training loss, the risk score, Harrell's C-index and cluster
bootstraps of it."""

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def discrete_time_nll(hazard_logits: torch.Tensor, event: torch.Tensor, time_bin: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood of the discrete-time (logistic hazard) model.

    Event in bin k:     log L = log h_k + sum_{m<k} log(1 - h_m)
    Censored in bin k:  log L = sum_{m<=k} log(1 - h_m)

    hazard_logits [B, K] (pre-sigmoid); event [B] (1 = event, 0 = censored); time_bin [B]."""
    K = hazard_logits.shape[1]
    log_h = F.logsigmoid(hazard_logits)
    log_1mh = F.logsigmoid(-hazard_logits)
    bins = torch.arange(K, device=hazard_logits.device).unsqueeze(0)
    tb = time_bin.unsqueeze(1)
    survived = (bins < tb).float()
    at_bin = (bins == tb).float()
    log_lik = (log_1mh * survived).sum(dim=1)
    ev = event.float()
    log_lik += ev * (log_h * at_bin).sum(dim=1) + (1 - ev) * (log_1mh * at_bin).sum(dim=1)
    return -log_lik.mean()


def risk_score_from_survival(survival_probs: np.ndarray) -> np.ndarray:
    """Scalar risk for concordance (higher = earlier event): the per-bin event probabilities
    1 - S(k) summed over the bins. It is monotone in the hazards and does not saturate near 1
    for high-risk samples the way 1 - S(last bin) does."""
    return (1.0 - survival_probs).sum(axis=1)


def concordance_index(event: np.ndarray, time: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C-index on continuous time (scikit-survival)."""
    from sksurv.metrics import concordance_index_censored
    c, *_ = concordance_index_censored(np.asarray(event).astype(bool), time, risk)
    return c


def _cluster_rows(pids: np.ndarray) -> Dict:
    return {p: np.where(pids == p)[0] for p in np.unique(pids)}


def paired_bootstrap_cindex(eval_a: Dict, eval_b: Dict, n_boot: int = 2000, seed: int = 0,
                            alternative: str = 'greater') -> Dict:
    """Cluster bootstrap of the C-index difference A - B.

    Whole clusters (patients or counties) are resampled with replacement, so correlated samples of
    one cluster move together; both models' C-index is recomputed on every resample. Both
    evaluation dicts must come from the same data, row for row.

    alternative: 'greater' (H1: A beats B; p = P(diff <= 0)) or 'two-sided'."""
    rng = np.random.default_rng(seed)
    event, time, risk_a, risk_b = eval_a['event'], eval_a['time'], eval_a['risk'], eval_b['risk']
    pids = eval_a['patient_id']
    if not np.array_equal(pids, eval_b['patient_id']):
        raise ValueError("eval_a and eval_b must be evaluated on the same data (cluster ids differ).")
    obs_diff = eval_a['cindex'] - eval_b['cindex']
    unique_pids = np.unique(pids)
    idx_by_pid = _cluster_rows(pids)
    diffs = []
    for _ in range(n_boot):
        rows = np.concatenate([idx_by_pid[p] for p in rng.choice(unique_pids, size=len(unique_pids), replace=True)])
        if event[rows].sum() == 0:                 # a resample without events has no C-index
            continue
        diffs.append(concordance_index(event[rows], time[rows], risk_a[rows])
                     - concordance_index(event[rows], time[rows], risk_b[rows]))
    diffs = np.asarray(diffs)
    if diffs.size == 0:
        return {'obs_diff': float(obs_diff), 'p_value': float('nan'), 'boot_mean': float('nan'),
                'ci95': (float('nan'), float('nan')), 'n_boot_effective': 0}
    if alternative == 'greater':
        p_value = float(np.mean(diffs <= 0.0))
    else:
        p_value = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {'obs_diff': float(obs_diff), 'boot_mean': float(diffs.mean()),
            'ci95': (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
            'p_value': p_value, 'n_boot_effective': int(diffs.size)}


def bootstrap_cindex_ci(ev: Dict, n_boot: int = 2000, seed: int = 0) -> Dict:
    """Cluster bootstrap 95% interval of one model's C-index."""
    rng = np.random.default_rng(seed)
    event, time, risk, pids = ev['event'], ev['time'], ev['risk'], ev['patient_id']
    uniq = np.unique(pids)
    idx_by = _cluster_rows(pids)
    cs = []
    for _ in range(n_boot):
        rows = np.concatenate([idx_by[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
        if event[rows].sum() == 0:
            continue
        cs.append(concordance_index(event[rows], time[rows], risk[rows]))
    cs = np.asarray(cs)
    if cs.size == 0:
        return {'cindex': float(ev['cindex']), 'ci95': (float('nan'), float('nan')), 'n_boot_effective': 0}
    return {'cindex': float(ev['cindex']),
            'ci95': (float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5))),
            'n_boot_effective': int(cs.size)}
