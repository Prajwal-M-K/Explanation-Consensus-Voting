"""Voting rules that combine the members' explanations into a consensus, and shortcut admission.

Every rule works per sample on the members' group importances (|seed-mean attribution|) or their
rank-normalised versions (scaled ranks in (0, 1], 1 = most important group):

    mean rank      mean of the members' scaled ranks (the consensus of the main analysis)
    lineage mean   mean rank within lineages first (trees | attention / state space | ODE | additive)
    mean score     mean of the members' importances normalised to sum to 1 per sample
    median rank    median of the members' scaled ranks
    top-k votes    number of members placing the group in their own top k (ties: mean rank)
    unanimity      the group is in the top k only if every member places it in its own top k
    copeland       group g beats h on a sample if more members rank g above h than h above g; score =
                   wins + half the ties (ties in the score: mean rank)

A group is ADMITTED on a sample when it is in the consensus top k. Exact ties in a consensus score
are broken by group order (np.argsort); admitted_shared gives the admission with tied places shared
at random instead.
"""

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .attribution import rank_normalize, seed_mean
from .design import LINEAGE, MAIN_CONFIG, RUNS_ROOT, TOP_K, runs_dir
from .experiments import load_attr

K = TOP_K
AGGS = ['mean rank', 'lineage mean', 'mean score', 'median rank', 'top-k votes', 'unanimity']


def aggregate(name: str, imps: Dict[str, np.ndarray], ranks: Dict[str, np.ndarray],
              members: Sequence[str]) -> np.ndarray:
    """Consensus score [N, G] of a ranked rule over `members` (higher = more important)."""
    R = np.stack([ranks[m] for m in members])                      # [M, N, G]
    if name == 'mean rank':
        return R.mean(axis=0)
    if name == 'lineage mean':
        by = {}
        for m in members:
            by.setdefault(LINEAGE[m], []).append(ranks[m])
        return np.mean([np.mean(v, axis=0) for v in by.values()], axis=0)
    if name == 'mean score':
        S = np.stack([imps[m] / np.maximum(imps[m].sum(axis=1, keepdims=True), 1e-12) for m in members])
        return S.mean(axis=0)
    if name == 'median rank':
        return np.median(R, axis=0)
    if name == 'top-k votes':
        top = np.argsort(-R, axis=2)[:, :, :K]                       # [M, N, K]
        votes = np.zeros(R.shape[1:])
        for mi in range(R.shape[0]):
            np.put_along_axis(votes, top[mi], np.take_along_axis(votes, top[mi], axis=1) + 1, axis=1)
        return votes + 1e-3 * R.mean(axis=0)
    raise ValueError(name)


def admitted(cons: np.ndarray, j: int, k: int = K) -> float:
    """Share of samples with group j in the top k of the consensus score `cons` [N, G]."""
    return float((np.argsort(-cons, axis=1)[:, :k] == j).any(axis=1).mean())


def admission(agg: str, imps, ranks, members: Sequence[str], j: int) -> float:
    """Share of samples on which rule `agg` (any of AGGS) admits group j."""
    if agg == 'unanimity':
        R = np.stack([ranks[m] for m in members])                  # [M, N, G]
        in_top = (np.argsort(-R, axis=2)[:, :, :K] == j).any(axis=2)  # [M, N]
        return float(in_top.all(axis=0).mean())
    return admitted(aggregate(agg, imps, ranks, members), j)


def copeland_admits(ranks: Dict[str, np.ndarray], members: Sequence[str], j: int) -> np.ndarray:
    """Per sample: is group j in the Copeland top K over `members`?"""
    R = np.stack([ranks[m] for m in members])                       # [M, N, G]
    above = (R[:, :, :, None] > R[:, :, None, :]).sum(axis=0)       # [N, G, G]: members ranking g above h
    wins = (above > above.transpose(0, 2, 1)).sum(axis=2)
    ties = (above == above.transpose(0, 2, 1)).sum(axis=2) - 1      # minus the diagonal
    score = wins + 0.5 * ties + 1e-3 * R.mean(axis=0)
    return (np.argsort(-score, axis=1)[:, :K] == j).any(axis=1)


def admitted_shared(cons: np.ndarray, j: int, tol: float = 1e-9) -> np.ndarray:
    """Per sample: probability that group j is in the top K when tied places are shared at random."""
    s_ = cons[:, [j]]
    above = (cons > s_ + tol).sum(axis=1)
    tied = (np.abs(cons - s_) <= tol).sum(axis=1) - 1
    return np.clip((K - above) / (tied + 1), 0, 1)


def importances(store, stage: str, config: str, zoo: List[str], seeds: List[int]
                ) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """(group names, {model: |seed-mean attribution|}, {model: scaled ranks}) of stored runs."""
    a = load_attr(store, stage, config, zoo, seeds)
    imps = {m: np.abs(seed_mean(a[m])) for m in zoo}
    return a['_groups'], imps, {m: rank_normalize(v) for m, v in imps.items()}


def cohort_runs(runs_root: str = RUNS_ROOT) -> Dict[str, Tuple[str, str]]:
    """{cohort: (runs folder, main configuration)} for the cohorts whose runs folder exists."""
    out = {c: (runs_dir(c, runs_root), cfg) for c, cfg in MAIN_CONFIG.items()}
    return {c: v for c, v in out.items() if os.path.isdir(v[0])}
