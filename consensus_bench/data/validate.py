"""Checks of a prepared cohort before any training (the data contract); run by the data stage.

Errors mean the arrays break an assumption the models or analyses rely on. Warnings are things a
human should look at (low event counts, empty bins, constant columns, a split statistic that does
not look train-standardised). Every number is aggregate (counts, rates, correlations).
"""

from typing import Dict, List, Optional

import numpy as np

from .groups import group_cells, validate_groups
from .survdata import SPLITS, SurvData, time_to_bin


def validate_splits(splits: Dict[str, SurvData], groups: Optional[Dict] = None,
                    split_kind: str = 'patient', min_events: int = 50, verbose: bool = True) -> Dict:
    errors: List[str] = []
    warnings: List[str] = []
    lay = splits['train'].layout
    U, F, K = lay.num_units, lay.num_feats, lay.num_bins

    def err(msg):
        errors.append(msg)

    def warn(msg):
        warnings.append(msg)

    for s in SPLITS:
        if s not in splits:
            err(f"split {s!r} missing")
    report = {'layout': {'cohort': lay.cohort, 'units': U, 'features': F, 'bins': list(lay.bin_edges),
                         'horizon_bin': lay.horizon_bin, 'time_unit': lay.time_unit}}
    for s, d in splits.items():
        N, Ud, T, Fd = d.node.shape
        r = {'samples': N, 'clusters': int(len(np.unique(d.patient_id))), 'T': T,
             'globals': d.num_global, 'event_rate': float(d.event.mean()) if N else float('nan'),
             'events': int(d.event.sum()),
             'events_per_bin': np.bincount(d.time_bin[d.event == 1], minlength=K).tolist(),
             'censored_per_bin': np.bincount(d.time_bin[d.event == 0], minlength=K).tolist(),
             'vlen_median': float(np.median(d.vlen)) if N else float('nan'),
             'share_single_step': float((d.vlen == 1).mean()) if N else float('nan')}
        report[s] = r
        if d.layout != lay:
            err(f"{s}: layout differs from train")
        if (Ud, Fd) != (U, F):
            err(f"{s}: node shape {d.node.shape} does not match layout U={U}, F={F}")
        if d.glob.shape != (N, len(d.global_names)):
            err(f"{s}: glob shape {d.glob.shape} vs {len(d.global_names)} names")
        for name, a in (('node', d.node), ('glob', d.glob), ('delta_t', d.delta_t), ('time', d.time)):
            if not np.all(np.isfinite(a)):
                err(f"{s}: non-finite values in {name}")
        if N == 0:
            err(f"{s}: no samples")
            continue
        if d.vlen.min() < 1 or d.vlen.max() > T:
            err(f"{s}: visit lengths outside [1, {T}]")
        pad = np.arange(T)[None, :] >= d.vlen[:, None]
        if np.any(d.node[np.broadcast_to(pad[:, None, :, None], d.node.shape)] != 0):
            err(f"{s}: padded steps are not zero in node")
        if np.any(d.delta_t[pad] != 0) or np.any(d.delta_t < 0):
            err(f"{s}: delta_t negative or non-zero on padding")
        if not set(np.unique(d.event)).issubset({0, 1}):
            err(f"{s}: event is not 0/1")
        if np.any(d.time <= 0):
            err(f"{s}: non-positive event/censoring times")
        if not np.array_equal(d.time_bin, time_to_bin(d.time, lay)):
            err(f"{s}: time_bin inconsistent with time and the layout's bin edges")
        if r['events'] < min_events:
            warn(f"{s}: only {r['events']} events (< {min_events})")
        if any(v == 0 for v in r['events_per_bin']):
            warn(f"{s}: a survival bin has no events {r['events_per_bin']}")
        if r['share_single_step'] > 0.5:
            warn(f"{s}: {r['share_single_step']:.0%} of samples have a single step (sequence models see no history)")

    # clusters across splits
    ids = {s: set(np.asarray(splits[s].patient_id).tolist()) for s in SPLITS if s in splits}
    if split_kind == 'patient':
        for a in SPLITS:
            for b in SPLITS:
                if a < b and a in ids and b in ids and ids[a] & ids[b]:
                    err(f"{len(ids[a] & ids[b])} clusters appear in both {a} and {b} (patient-level split expected)")
    else:
        report['shared_clusters_train_test'] = len(ids['train'] & ids['test'])

    # train standardisation
    tr = splits['train']
    real = np.arange(tr.node.shape[2])[None, :] < tr.vlen[:, None]
    x = tr.node.transpose(0, 2, 1, 3)[real]                       # [n_real_steps, U, F]
    mu, sd = x.mean(axis=0), x.std(axis=0)
    report['train_node_abs_mean_max'] = float(np.abs(mu).max())
    report['train_glob_abs_mean_max'] = float(np.abs(tr.glob.mean(axis=0)).max())
    if np.abs(mu).max() > 0.25:
        warn(f"train node features do not look standardised (max |mean| {np.abs(mu).max():.2f})")
    const = [tr.global_names[j] for j in np.flatnonzero(tr.glob.std(axis=0) < 1e-6)]
    const_cells = int((sd < 1e-6).sum())
    report['constant_globals'] = const
    report['constant_unit_features'] = const_cells
    if const:
        warn(f"{len(const)} constant global columns in train: {const[:8]}")

    if groups is not None:
        try:
            validate_groups(groups, tr.num_global, U, F)
        except ValueError as e:
            err(f"feature groups: {e}")
        report['groups'] = {g: {'units': len(v['nodes']), 'feats': v.get('feats', 'all'),
                                'globals': len(v['globals']), 'delta_t': v['delta_t']} for g, v in groups.items()}

    report['errors'], report['warnings'] = errors, warnings
    if verbose:
        print_report(report)
    return report


def design_check(train: SurvData, groups: Dict, spec=None, threshold: float = 0.8,
                 min_coverage: float = 0.8, verbose: bool = True) -> Dict:
    """Check the fixed planted-truth design against the REAL training inputs.
    A REVIEW verdict (not an error) blocks the calibrate stage until the design is reconsidered
    or --accept-design is passed; the pipeline never changes the design itself.

    D1  the four driver inputs (static, interaction a / b, temporal) sit in four distinct groups
    D2  no OTHER group holds a near-copy (|r| > threshold) of a static / interaction input
    D3  coverage: the static / interaction inputs are measured (not imputed) for >= min_coverage
        of samples, and the temporal curvature is defined and non-zero for >= min_coverage
    D4  the temporal driver is not readable from the index step (|r| <= threshold with every
        static-member input), or the static members could learn it"""
    from ..synth import raw_driver_terms, ref_groups, spec_for
    spec = spec or spec_for(train)
    names, F = train.global_names, train.node.shape[-1]
    reasons, rep = [], {}

    refs = {'static': spec.static, 'interaction_a': spec.interaction[0], 'interaction_b': spec.interaction[1],
            'temporal': spec.temporal}
    home = {k: ref_groups(groups, names, r, F) for k, r in refs.items()}
    rep['driver_groups'] = home
    flat = [g for gs in home.values() for g in gs]
    if any(len(gs) != 1 for gs in home.values()) or len(set(flat)) != len(flat):
        reasons.append(f"D1: driver inputs do not sit in four distinct groups: {home}")

    X = train.static_features().astype(float)
    n_node = X.shape[1] - train.num_global
    col_group = np.empty(X.shape[1], dtype=object)
    for g, v in groups.items():
        for (r, f) in group_cells(v, F):
            col_group[r * F + f] = g
        for j in v['globals']:
            col_group[n_node + j] = g
    sd = X.std(axis=0)
    Xs = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)

    def corr_by_group(v):
        v = (v - v.mean()) / (v.std() + 1e-12)
        r = np.abs((Xs * v[:, None]).mean(axis=0))
        r[sd == 0] = 0.0
        return {g: float(r[col_group == g].max()) for g in groups}

    def col_of(ref):
        return n_node + train.global_index(ref[1]) if ref[0] == 'glob' else None

    rep['proxies'], rep['coverage'] = {}, {}
    for k in ('static', 'interaction_a', 'interaction_b'):
        ref = refs[k]
        cols = [col_of(ref)] if ref[0] == 'glob' else [u * F + ref[2] for u in ref[1]]
        v = X[:, cols].mean(axis=1)
        by_g = corr_by_group(v)
        others = {g: r for g, r in by_g.items() if g not in home[k]}
        top = max(others, key=others.get)
        rep['proxies'][k] = {'max_other_group': top, 'max_abs_r': others[top]}
        if others[top] > threshold:
            reasons.append(f"D2: {k} input has a near-copy in group {top!r} (|r| = {others[top]:.2f})")
        cov = float((X[:, cols] != 0).any(axis=1).mean())
        rep['coverage'][k] = cov
        if cov < min_coverage:
            reasons.append(f"D3: {k} input measured for only {cov:.0%} of samples")

    t = raw_driver_terms(train, spec)
    ok = t['_temporal_ok'] & (t['temporal'] != 0)
    rep['coverage']['temporal'] = float(ok.mean())
    if ok.mean() < min_coverage:
        reasons.append(f"D3: temporal curvature defined and non-zero for only {ok.mean():.0%} of samples")
    by_g = corr_by_group(np.where(t['_temporal_ok'], t['temporal'], 0.0))
    top = max(by_g, key=by_g.get)
    rep['temporal_index_step'] = {'max_group': top, 'max_abs_r': by_g[top]}
    if by_g[top] > threshold:
        reasons.append(f"D4: the temporal driver is readable from the index step (group {top!r}, |r| = {by_g[top]:.2f})")

    rep['status'] = 'REVIEW' if reasons else 'PASS'
    rep['reasons'] = reasons
    if verbose:
        print(f"design check ({train.layout.cohort}): driver groups {home}")
        for k, p in rep['proxies'].items():
            print(f"  {k:14s} coverage {rep['coverage'][k]:.2f} | strongest copy outside its group: "
                  f"{p['max_other_group']} |r| {p['max_abs_r']:.2f}")
        ti = rep['temporal_index_step']
        print(f"  temporal       coverage {rep['coverage']['temporal']:.2f} | strongest index-step correlate: "
              f"{ti['max_group']} |r| {ti['max_abs_r']:.2f}")
        for r in reasons:
            print('  REVIEW:', r)
        print('DESIGN CHECK', rep['status'])
    return rep


def print_report(rep: Dict) -> None:
    L = rep['layout']
    print(f"cohort {L['cohort']}: {L['units']} units x {L['features']} features, bins {L['bins']} "
          f"({L['time_unit']}), risk horizon = end of bin {L['horizon_bin']}")
    for s in SPLITS:
        if s in rep:
            r = rep[s]
            print(f"  {s:5s} N={r['samples']:6d} clusters={r['clusters']:5d} T={r['T']} G={r['globals']} "
                  f"events={r['events']} ({r['event_rate']:.3f}) per bin {r['events_per_bin']} | "
                  f"median steps {r['vlen_median']:.0f}, single-step {r['share_single_step']:.0%}")
    if 'shared_clusters_train_test' in rep:
        print(f"  temporal split: {rep['shared_clusters_train_test']} clusters in both train and test (expected)")
    print(f"  train standardisation: max |mean| node {rep['train_node_abs_mean_max']:.3f}, "
          f"glob {rep['train_glob_abs_mean_max']:.3f}; constant unit-feature cells {rep['constant_unit_features']}")
    if 'groups' in rep:
        print('  groups:', ', '.join(f"{g}({v['units']}u/{v['globals']}g{'/dt' if v['delta_t'] else ''})"
                                     for g, v in rep['groups'].items()))
    for w in rep['warnings']:
        print('  WARNING:', w)
    for e in rep['errors']:
        print('  ERROR:', e)
    print('VALIDATION', 'FAILED' if rep['errors'] else 'PASSED')
