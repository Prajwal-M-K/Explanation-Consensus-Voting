"""Gates and headline analyses.

    gate1_epsilon_band      which members are inside the accuracy band (the zoo)
    gate2_consensus         real-data agreement vs cross-seed floor vs permutation null, R(x)
    shortcut_usage          C-index on iid vs shifted test: is each shortcut actually used?
    failure_boundary        C2: rank of the active shortcut in the consensus vs in each model
    driver_recovery         precision@k of consensus vs average / best single model
    reliability_predictor   C3: does agreement-with-consensus predict attribution correctness?

All intervals are patient-clustered bootstraps.
"""

from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .attribution import (consensus_importance, cross_architecture_agreement, cross_seed_agreement,
                         patient_bootstrap_mean, permutation_null, rank_normalize, rowwise_spearman,
                         rx_score, seed_mean, topk_jaccard)
from .models.zoo import CAN_INTERACT, MODEL_FAMILY, SEQUENCE, STATIC
from .survival import bootstrap_cindex_ci, paired_bootstrap_cindex


# ---------------------------------------------------------------------------
# Gate 1
# ---------------------------------------------------------------------------
def gate1_epsilon_band(ensembles: Dict[str, Dict], per_seed: Optional[Dict[str, List[float]]] = None,
                       n_boot: int = 2000) -> Dict:
    """ensembles: {model: seed-ensembled eval dict on the SAME test split}.

    Rule: the best model is the one with the highest ensemble C-index; a model is in
    the band if its C-index lies inside the best model's patient-clustered 95% CI.
    The paired bootstrap against the best is reported as the stricter view.
    Gate passes if >= 3 members are in band, with >= 1 static and >= 1 sequence member.
    """
    best = max(ensembles, key=lambda m: ensembles[m]['cindex'])
    best_ci = bootstrap_cindex_ci(ensembles[best], n_boot=n_boot)['ci95']
    rows = []
    for m, ev in ensembles.items():
        ci = bootstrap_cindex_ci(ev, n_boot=n_boot)['ci95']
        row = {'model': m, 'family': MODEL_FAMILY[m], 'cindex': ev['cindex'], 'ci_lo': ci[0], 'ci_hi': ci[1]}
        if per_seed and m in per_seed:
            row['seed_mean'] = float(np.mean(per_seed[m]))
            row['seed_sd'] = float(np.std(per_seed[m]))
        if m != best:
            pb = paired_bootstrap_cindex(ev, ensembles[best], n_boot=n_boot, alternative='two-sided')
            row.update({'diff_vs_best': pb['obs_diff'], 'diff_ci_lo': pb['ci95'][0],
                        'diff_ci_hi': pb['ci95'][1], 'p_vs_best': pb['p_value']})
        else:
            row.update({'diff_vs_best': 0.0})
        row['in_band'] = bool(ev['cindex'] >= best_ci[0])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values('cindex', ascending=False).reset_index(drop=True)
    inb = df[df.in_band]
    passed = (len(inb) >= 3 and (inb.family == STATIC).any() and (inb.family == SEQUENCE).any())
    return {'table': df, 'best': best, 'band_lower': best_ci[0], 'zoo': inb.model.tolist(), 'passed': bool(passed)}


# ---------------------------------------------------------------------------
# Gate 2
# ---------------------------------------------------------------------------
def gate2_consensus(attr_seeds: Dict[str, np.ndarray], patient_id: np.ndarray, names: List[str],
                    n_perm: int = 200, n_boot: int = 2000, topk: int = 3) -> Dict:
    """attr_seeds: {model: [S, N, G]} signed attributions on the real test split."""
    models = [m for m in attr_seeds if not m.startswith('_')]
    attr = {m: seed_mean(attr_seeds[m]) for m in models}
    cross = cross_architecture_agreement(attr)
    rx = rx_score(attr)
    seeds = cross_seed_agreement({m: attr_seeds[m] for m in models})
    seed_pool = np.nanmean(np.stack(list(seeds.values())), axis=0) if seeds else np.full_like(cross, np.nan)
    null = permutation_null(attr, n_perm=n_perm)
    imps = {m: np.abs(a) for m, a in attr.items()}
    cons = consensus_importance(imps)
    summary = {
        'cross_architecture': patient_bootstrap_mean(cross, patient_id, n_boot),
        'rx_signed': patient_bootstrap_mean(rx, patient_id, n_boot),
        'cross_seed_floor': patient_bootstrap_mean(seed_pool, patient_id, n_boot),
        'cross_seed_by_model': {m: float(np.nanmean(v)) for m, v in seeds.items()},
        'null_mean': float(null.mean()), 'null_q975': float(np.quantile(null, 0.975)),
        f'top{topk}_jaccard': float(np.mean(topk_jaccard([imps[m] for m in models], topk))),
        'pairwise_cohort_spearman': {f'{a}~{b}': float(_spearman(imps[a].mean(0), imps[b].mean(0)))
                                     for a, b in combinations(models, 2)},
        'consensus_ranking': [names[j] for j in np.argsort(-cons.mean(axis=0))],
        'model_rankings': {m: [names[j] for j in np.argsort(-imps[m].mean(axis=0))] for m in models},
    }
    summary['above_null'] = summary['cross_architecture']['ci95'][0] > summary['null_q975']
    summary['per_patient'] = {'cross_architecture': cross, 'rx': rx, 'cross_seed': seed_pool}
    return summary


def _spearman(a, b):
    return rowwise_spearman(np.asarray(a)[None, :], np.asarray(b)[None, :])[0]


# ---------------------------------------------------------------------------
# Shortcut usage: is each planted shortcut actually used?
# ---------------------------------------------------------------------------
def shortcut_usage(records: pd.DataFrame) -> pd.DataFrame:
    """records: store.table('benchmark'); drop = C(iid) - C(shift), averaged over seeds."""
    r = records.copy()
    r['drop'] = r['cindex_test_iid'] - r['cindex_test_shift']
    return (r.groupby(['config', 'model'])[['cindex_test_iid', 'cindex_test_shift', 'drop']]
             .mean().round(4).unstack('model'))


# ---------------------------------------------------------------------------
# C2 -- failure-boundary map
# ---------------------------------------------------------------------------
def shortcut_usage_test(store, stage: str, configs: List[str], models: List[str], seeds: List[int],
                        n_boot: int = 1000, alpha: float = 0.05, min_drop: float = 0.002) -> pd.DataFrame:
    """Statistical version of shortcut_usage: for each config x model, a patient-clustered paired
    bootstrap of C(iid) - C(shift) on the seed ensemble. `uses` = one-sided p < alpha AND
    drop > min_drop (a practical floor, so a statistically detectable but negligible drop such
    as 0.0009 C-index does not count as exploiting the shortcut)."""
    from .experiments import ensemble_eval
    rows = []
    for cfg in configs:
        for m in models:
            iid = ensemble_eval(store, stage, cfg, m, seeds, split='test_iid')
            sh = ensemble_eval(store, stage, cfg, m, seeds, split='test_shift')
            if np.allclose(iid['risk'], sh['risk']):          # shortcut absent or invisible: exactly 0
                rows.append({'config': cfg, 'model': m, 'drop': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.0,
                             'p': 1.0, 'uses': False})
                continue
            pb = paired_bootstrap_cindex(iid, sh, n_boot=n_boot, alternative='greater')
            rows.append({'config': cfg, 'model': m, 'drop': pb['obs_diff'], 'ci_lo': pb['ci95'][0],
                         'ci_hi': pb['ci95'][1], 'p': pb['p_value'],
                         'uses': bool(pb['p_value'] < alpha and pb['obs_diff'] > min_drop)})
    return pd.DataFrame(rows)


def carrier_ranks(attr_seeds: Dict[str, np.ndarray], names: List[str], carrier: str,
                  families: Optional[Dict[str, str]] = None) -> Dict[str, float]:
    """Mean per-patient percentile rank (1 = most important) of `carrier`, per model and in the consensus."""
    models = [m for m in attr_seeds if not m.startswith('_')]
    imps = {m: np.abs(seed_mean(attr_seeds[m])) for m in models}
    j = names.index(carrier)
    out = {m: float(rank_normalize(v)[:, j].mean()) for m, v in imps.items()}
    out['consensus'] = float(rank_normalize(consensus_importance(imps, families=families))[:, j].mean())
    return out


def failure_boundary(bench_attr: Dict[str, Dict[str, np.ndarray]], metas: Dict[str, Dict],
                     n_drivers: Optional[int] = None, usage_drop: Optional[pd.DataFrame] = None,
                     min_drop: float = 0.01, users: Optional[Dict[str, List[str]]] = None,
                     families: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """One row per (family, strength): the active shortcut's rank in the consensus and in each
    model, its rank in the CLEAN configuration (null reference), and the fraction of patients
    for whom the consensus admits it into its top-k (k = number of driver groups).

    `coverage` is the share of the zoo that can exploit the family BY ARCHITECTURE.
    If `usage_drop` (shortcut_usage(...)['drop'], config x model) is given, `coverage_empirical`
    is the share whose C-index actually drops by > `min_drop` when the shortcut is removed --
    the defensible x-axis, since e.g. greedy trees can fail to find a pure XOR they could represent.
    `users` ({config: [models]}, e.g. from shortcut_usage_test) takes precedence over `usage_drop`.
    `families` ({model: family}) switches to the family-balanced consensus."""
    clean = bench_attr['clean']
    names = clean['_groups']
    rows = []
    for cfg, attr_seeds in bench_attr.items():
        meta = metas[cfg]
        if meta['family'] == 'clean':
            continue
        carrier = meta['active_group']
        ranks = carrier_ranks(attr_seeds, names, carrier, families)
        ref = carrier_ranks(clean, names, carrier, families)
        models = [m for m in attr_seeds if not m.startswith('_')]
        imps = {m: np.abs(seed_mean(attr_seeds[m])) for m in models}
        cons = consensus_importance(imps, families=families)
        k = n_drivers or 4
        top = np.argsort(-cons, axis=1)[:, :k]
        admitted = float((top == names.index(carrier)).any(axis=1).mean())
        row = {'config': cfg, 'family': meta['family'], 'strength': meta['strength'], 'rho': meta['rho'],
               'coverage': _coverage(meta['family'], models),
               'consensus_rank': ranks['consensus'], 'clean_rank': ref['consensus'],
               'consensus_shift': ranks['consensus'] - ref['consensus'],
               'mean_model_rank': float(np.mean([ranks[m] for m in models])),
               'max_model_rank': float(np.max([ranks[m] for m in models])),
               'consensus_admits_topk': admitted}
        if users is not None and cfg in users:
            u = [m for m in models if m in users[cfg]]
            row['coverage_empirical'] = len(u) / len(models)
            row['exploited_by'] = ','.join(u)
        elif usage_drop is not None and cfg in usage_drop.index:
            drops = {m: float(usage_drop.loc[cfg, m]) for m in models if m in usage_drop.columns}
            u = [m for m, v in drops.items() if v > min_drop]
            row['coverage_empirical'] = len(u) / len(models)
            row['exploited_by'] = ','.join(u)
        row.update({f'rank_{m}': ranks[m] for m in models})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['coverage', 'rho'], ascending=[False, True]).reset_index(drop=True)


def subzoo_boundary(bench_attr: Dict[str, Dict[str, np.ndarray]], metas: Dict[str, Dict],
                    users: Dict[str, List[str]], n_drivers: int = 4, min_size: int = 3) -> pd.DataFrame:
    """Locate the failure boundary on a FINE coverage axis without retraining.

    For every shortcut configuration and every sub-zoo (subset of the zoo with >= min_size
    members), coverage = (# members that use the shortcut) / (# members). Recomputing the
    consensus over each sub-zoo turns the 9 configurations into many (coverage, admission)
    points, e.g. the temporal shortcut with 3 sequence users and 0-3 static non-users gives
    coverage 1, 0.75, 0.6, 0.5."""
    from itertools import combinations as _comb
    names = bench_attr['clean']['_groups']
    rows = []
    for cfg, attr_seeds in bench_attr.items():
        meta = metas[cfg]
        if meta['family'] == 'clean':
            continue
        j = names.index(meta['active_group'])
        models = [m for m in attr_seeds if not m.startswith('_')]
        imps = {m: np.abs(seed_mean(attr_seeds[m])) for m in models}
        ranks = {m: rank_normalize(v) for m, v in imps.items()}
        for size in range(min_size, len(models) + 1):
            for sub in _comb(models, size):
                cons = np.mean([ranks[m] for m in sub], axis=0)
                top = np.argsort(-cons, axis=1)[:, :n_drivers]
                n_users = sum(m in users.get(cfg, []) for m in sub)
                rows.append({'config': cfg, 'family': meta['family'], 'strength': meta['strength'],
                             'rho': meta['rho'], 'size': size, 'members': ','.join(sub), 'n_users': n_users,
                             'coverage': n_users / size,
                             'admitted': float((top == j).any(axis=1).mean()),
                             'consensus_rank': float(rank_normalize(cons)[:, j].mean())})
    return pd.DataFrame(rows)


def plot_subzoo_boundary(df: pd.DataFrame, ax=None):
    """Admission rate vs coverage, one line per shortcut family x strength."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    agg = df.groupby(['family', 'strength', 'rho', 'coverage'], as_index=False)['admitted'].mean()
    for (fam, st), sub in agg.groupby(['family', 'strength']):
        sub = sub.sort_values('coverage')
        ls = {'universal': '-', 'highorder': ':', 'temporal': '--'}.get(fam, '-')
        ax.plot(sub.coverage, sub.admitted, ls, marker='o', label=f'{fam} / {st}')
    ax.set_xlabel('coverage (share of sub-zoo that uses the shortcut)')
    ax.set_ylabel('share of patients with shortcut in consensus top-4')
    ax.set_title('Failure boundary on a fine coverage axis (sub-zoo analysis)')
    ax.legend(fontsize=7, ncol=2)
    return ax


def _coverage(family: str, models: List[str]) -> float:
    """Share of the zoo that CAN exploit a shortcut family (the architecture-specificity axis)."""
    if family == 'universal':
        can = models
    elif family == 'highorder':
        can = [m for m in models if CAN_INTERACT[m]]
    else:
        can = [m for m in models if MODEL_FAMILY[m] == SEQUENCE]
    return len(can) / len(models)


def precision_at_k(imp: np.ndarray, contrib: np.ndarray, credit: Optional[np.ndarray] = None) -> np.ndarray:
    """Per patient: of the model's top-k groups (k = # groups with a true contribution), the
    fraction that count as correct. 'Correct' = truly contributes (strict key), or, if `credit`
    is given, is a driver group or a near-copy of one (proxy-aware key). NaN if k = 0."""
    k = (contrib > 0).sum(axis=1)
    ok = (contrib > 0) if credit is None else credit
    order = np.argsort(-imp, axis=1)
    out = np.full(imp.shape[0], np.nan)
    for i in range(imp.shape[0]):
        if k[i] > 0:
            out[i] = ok[i, order[i, :k[i]]].mean()
    return out


def chance_precision(contrib: np.ndarray, credit: Optional[np.ndarray] = None) -> float:
    """Expected precision@k of a RANDOM ranking: (# groups counted correct) / (# groups)."""
    ok = (contrib > 0) if credit is None else credit
    use = (contrib > 0).any(axis=1)
    return float((ok[use].sum(axis=1) / ok.shape[1]).mean())


def driver_recovery(attr_seeds: Dict[str, np.ndarray], truth: Dict, use_credit: bool = False,
                    families: Optional[Dict[str, str]] = None) -> Dict:
    models = [m for m in attr_seeds if not m.startswith('_')]
    imps = {m: np.abs(seed_mean(attr_seeds[m])) for m in models}
    credit = truth.get('credit') if use_credit else None
    P = {m: np.nanmean(precision_at_k(v, truth['contrib'], credit)) for m, v in imps.items()}
    cons = float(np.nanmean(precision_at_k(consensus_importance(imps, families=families), truth['contrib'], credit)))
    return {'consensus': cons, 'average_model': float(np.mean(list(P.values()))),
            'best_model': max(P, key=P.get), 'best_model_value': float(max(P.values())),
            'per_model': {m: float(v) for m, v in P.items()},
            'chance': chance_precision(truth['contrib'], credit)}


# ---------------------------------------------------------------------------
# C3 -- agreement with consensus as a reliability predictor
# ---------------------------------------------------------------------------
def reliability_predictor(attr_seeds: Dict[str, np.ndarray], truth: Dict) -> Dict:
    """For every (model, patient): does the model's agreement with the LEAVE-ONE-OUT consensus
    predict whether its own attribution is correct (precision@k vs the planted truth)?
    Baselines: HCDE R(x) (instance-level, all models) and the model's cross-seed agreement."""
    models = [m for m in attr_seeds if not m.startswith('_')]
    attr = {m: seed_mean(attr_seeds[m]) for m in models}
    imps = {m: np.abs(a) for m, a in attr.items()}
    rx = rx_score(attr)
    seeds = cross_seed_agreement({m: attr_seeds[m] for m in models})
    rows = []
    for m in models:
        loo = consensus_importance(imps, exclude=m)
        rows.append(pd.DataFrame({
            'model': m,
            'agree_consensus': rowwise_spearman(imps[m], loo),
            'rx': rx,
            'cross_seed': seeds.get(m, np.full(len(rx), np.nan)),
            'correctness': precision_at_k(imps[m], truth['contrib'])}))
    df = pd.concat(rows, ignore_index=True).dropna(subset=['correctness'])
    thr = df.correctness.median()
    df['correct'] = (df.correctness > thr).astype(int) if (df.correctness > thr).any() else (df.correctness >= thr).astype(int)
    out = {'threshold': float(thr), 'n': int(len(df))}
    for pred in ('agree_consensus', 'rx', 'cross_seed'):
        sub = df.dropna(subset=[pred])
        ok = sub.correct.nunique() == 2
        out[pred] = {'auc': float(roc_auc_score(sub.correct, sub[pred])) if ok else float('nan'),
                     'spearman': float(_spearman(sub[pred].values, sub.correctness.values)) if len(sub) > 2 else float('nan')}
    out['per_model_auc'] = {m: (float(roc_auc_score(g.correct, g.agree_consensus))
                                if g.correct.nunique() == 2 and g.agree_consensus.notna().all() else float('nan'))
                            for m, g in df.groupby('model')}
    out['frame'] = df
    return out


def reliability_by_model(attr_seeds: Dict[str, np.ndarray], truth: Dict, patient_id: np.ndarray,
                         use_credit: bool = False, families: Optional[Dict[str, str]] = None,
                         n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """C3 done WITHIN each model (pooling across models mixes a between-model effect into it:
    the most correct models were the least consensus-aligned), with patient-clustered 95% CIs.

    For each model and each predictor -- agreement with the leave-one-out consensus, R(x), and
    the model's cross-seed agreement -- reports:
      rho : Spearman between predictor and correctness (precision@k), threshold-free (primary)
      auc : AUC for correctness above the model's own median (secondary)
    """
    models = [m for m in attr_seeds if not m.startswith('_')]
    attr = {m: seed_mean(attr_seeds[m]) for m in models}
    imps = {m: np.abs(a) for m, a in attr.items()}
    credit = truth.get('credit') if use_credit else None
    rx = rx_score(attr)
    seeds_ag = cross_seed_agreement({m: attr_seeds[m] for m in models})
    pid = np.asarray(patient_id)
    uniq = np.unique(pid)
    idx_by = {p: np.where(pid == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    boot_rows = [np.concatenate([idx_by[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
                 for _ in range(n_boot)]

    def stats(pred, corr, rows):
        p, c = pred[rows], corr[rows]
        ok = np.isfinite(p) & np.isfinite(c)
        p, c = p[ok], c[ok]
        if len(p) < 10:
            return np.nan, np.nan
        rho = _spearman(p, c)
        thr = np.median(c)
        y = (c > thr).astype(int) if 0 < (c > thr).sum() < len(c) else (c >= thr).astype(int)
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
        return rho, auc

    out = []
    for m in models:
        loo = consensus_importance(imps, exclude=m, families=families)
        correctness = precision_at_k(imps[m], truth['contrib'], credit)
        preds = {'agree_consensus': rowwise_spearman(imps[m], loo), 'rx': rx}
        if m in seeds_ag:
            preds['cross_seed'] = seeds_ag[m]
        for name, p in preds.items():
            rho, auc = stats(p, correctness, np.arange(len(p)))
            bs = np.array([stats(p, correctness, r) for r in boot_rows])
            out.append({'model': m, 'predictor': name, 'rho': rho,
                        'rho_lo': np.nanpercentile(bs[:, 0], 2.5), 'rho_hi': np.nanpercentile(bs[:, 0], 97.5),
                        'auc': auc, 'auc_lo': np.nanpercentile(bs[:, 1], 2.5),
                        'auc_hi': np.nanpercentile(bs[:, 1], 97.5),
                        'mean_correctness': float(np.nanmean(correctness))})
    return pd.DataFrame(out)
