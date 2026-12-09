"""The consensus threshold on simulated rankings, with u, n and d set directly.

Each voter (model) scores G groups for N samples: score = mu + N(0, 1), ranked to (0, 1]. There are K
driver groups (mu = MU_D), one shortcut group and G - K - 1 noise groups (mu = 0). A fraction c of the
voters read the shortcut (mu = MU_U); the others see it at MU_N. All voters are exchangeable, so there is
no model family. Coverage c is varied on identical draws: the users are the first c * M voters.

For each setting the script reports admission of the shortcut into the consensus top K under five
voting rules (mean rank = Borda, median rank, top-k votes = k-approval, mean normalised score = score
voting with importance exp(score), unanimity), the realised u, n and d, and the mean-rank admission
predicted by the formula c > c* = (d - n) / (u - n) with n and d from the clean setting (c = 0) and u from
the users, as in the paper.

A second experiment crosses truth with readability at equal strength. Three drivers are read by every
voter; the fourth TRUE driver is read by a fraction c of the voters only (the others see it as noise); and a
shortcut of the same strength as the drivers is read by every voter. Both compete for the last place in
the top K. The script reports how often the partly read true driver and the fully read shortcut are in
the consensus top K.

Run from the repository root (CPU, seconds):
    python scripts/voting_sim.py      # prints tables; writes results/voting_sim/*.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from consensus_bench.design import RESULTS_ROOT

G, K, M, N = 16, 4, 24, 4000
DRIVERS = list(range(K))
S = K                                    # shortcut slot
BASE = dict(mu_d=2.0, mu_u=4.0, mu_n=-1.5)
SWEEPS = [('base', {})] + [(f'mu_d={v}', {'mu_d': v}) for v in (1.0, 3.0)] \
    + [(f'mu_u={v}', {'mu_u': v}) for v in (2.5, 6.0)] + [(f'mu_n={v}', {'mu_n': v}) for v in (0.0,)]
RULES = ['mean rank', 'median rank', 'top-k votes', 'mean score', 'unanimity']


def ranks_of(score):                     # [M, N, G] -> scaled ranks, 1 = most important
    return rankdata(score, axis=2) / score.shape[2]


def top_contains(cons, j):
    return (np.argsort(-cons, axis=1)[:, :K] == j).any(axis=1)


def in_top(R, j):                         # [M, N] does voter m place j in its top K
    return (np.argsort(-R, axis=2)[:, :, :K] == j).any(axis=2)


def consensus_hit(rule, score, R, j):
    if rule == 'mean rank':
        return top_contains(R.mean(0), j)
    if rule == 'median rank':
        return top_contains(np.median(R, 0) + 1e-6 * R.mean(0), j)
    if rule == 'top-k votes':
        top = np.argsort(-R, axis=2)[:, :, :K]
        votes = np.zeros(R.shape[1:])
        for m in range(R.shape[0]):
            np.put_along_axis(votes, top[m], np.take_along_axis(votes, top[m], axis=1) + 1, axis=1)
        return top_contains(votes + 1e-3 * R.mean(0), j)
    if rule == 'mean score':
        a = np.exp(score)
        return top_contains((a / a.sum(2, keepdims=True)).mean(0), j)
    if rule == 'unanimity':
        return in_top(R, j).all(0)
    raise ValueError(rule)


def make_scores(Z, mu, readers, slot, mu_read, mu_other):
    """Z: [M, N, G] noise. Drivers at mu['mu_d'], noise at 0; `slot` gets mu_read for the first
    `readers` voters and mu_other for the rest."""
    base = np.zeros(G)
    base[DRIVERS] = mu['mu_d']
    sc = Z + base
    sc[:readers, :, slot] += mu_read
    sc[readers:, :, slot] += mu_other
    return sc


def switch(g):                           # smallest coverage with rate >= 0.5
    hit = g[g.rate >= 0.5]
    return hit.coverage.min() if len(hit) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=RESULTS_ROOT, help='folder for the result tables')
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((M, N, G))
    coverages = list(range(M + 1))

    rows, fit = [], []
    for name, over in SWEEPS:
        mu = {**BASE, **over}
        sc0 = make_scores(Z, mu, 0, S, mu['mu_u'], mu['mu_n'])             # clean: no users
        R0 = ranks_of(sc0)
        n_clean = R0[:, :, S].mean(0)                                        # per sample
        others = [g for g in range(G) if g != S]
        d_clean = np.sort(R0.mean(0)[:, others], axis=1)[:, -K]
        sc1 = make_scores(Z, mu, M, S, mu['mu_u'], mu['mu_n'])             # all users
        u = ranks_of(sc1)[:, :, S].mean(0)
        cstar = (d_clean - n_clean) / np.maximum(u - n_clean, 1e-9)
        for nu in coverages:
            sc = make_scores(Z, mu, nu, S, mu['mu_u'], mu['mu_n'])
            R = ranks_of(sc)
            c = nu / M
            for rule in RULES:
                rows.append({'experiment': 'shortcut', 'setting': name, 'coverage': round(c, 4), 'rule': rule,
                             'rate': float(consensus_hit(rule, sc, R, S).mean())})
            fit.append({'setting': name, 'coverage': round(c, 4),
                        'observed': rows[-len(RULES)]['rate'], 'predicted': float((c > cstar).mean())})
        print(f'{name:9s} u={u.mean():.2f} n={n_clean.mean():.2f} d={d_clean.mean():.2f} '
              f'median c*={np.median(cstar):.2f}')

    # truth x readability: driver 3 read by a fraction c; shortcut read by all, at driver strength
    mu = BASE
    for nu in coverages:
        sc = make_scores(Z, mu, nu, DRIVERS[-1], 0.0, -mu['mu_d'])          # non-readers see driver 3 as noise
        sc[:, :, S] += mu['mu_d']                                            # shortcut read by every voter
        R = ranks_of(sc)
        for rule in RULES:
            for what, j in (('true driver, read by c', DRIVERS[-1]), ('shortcut, read by all', S)):
                rows.append({'experiment': what, 'setting': 'equal strength', 'coverage': round(nu / M, 4),
                             'rule': rule, 'rate': float(consensus_hit(rule, sc, R, j).mean())})

    D = pd.DataFrame(rows)
    F = pd.DataFrame(fit)
    pd.set_option('display.width', 220)
    show = [0, 6, 8, 10, 12, 13, 14, 16, 18, 20, 24]
    cols = [round(v / M, 4) for v in show]
    for exp in ('shortcut', 'true driver, read by c', 'shortcut, read by all'):
        t = D[(D.experiment == exp) & D.coverage.isin(cols)]
        print(f'\n{exp.upper()}: rate in consensus top {K} by coverage (M = {M} voters)')
        print(t.pivot_table(index=['setting', 'rule'], columns='coverage', values='rate', sort=False)
              .round(2).to_string())




    sw = D.groupby(['experiment', 'setting', 'rule'], sort=False).apply(switch, include_groups=False)
    print('\nSWITCH COVERAGE (smallest c with rate >= 0.5)')
    print(sw.unstack('rule')[RULES].to_string())
    F['abs_err'] = (F.observed - F.predicted).abs()
    print('\nFORMULA (mean rank): mean absolute error of predicted admission across coverages')
    print(F.groupby('setting', sort=False).abs_err.mean().round(3).to_string())
    out = os.path.join(args.results, 'voting_sim')
    os.makedirs(out, exist_ok=True)
    D.to_csv(os.path.join(out, 'rates.csv'), index=False)
    F.to_csv(os.path.join(out, 'formula_fit.csv'), index=False)


if __name__ == '__main__':
    main()
