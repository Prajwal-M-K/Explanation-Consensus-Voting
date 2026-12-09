"""Fast checks that need no data: fake raw files, the loaders, the planted-truth generator, the
models' forward passes, attribution and the voting rules. Run with:  pytest -q"""

import numpy as np
import pytest
import torch

from consensus_bench.attribution import group_attribution, rank_normalize
from consensus_bench.data import fixtures
from consensus_bench.data.groups import validate_groups
from consensus_bench.data.registry import build_groups, load_cohort
from consensus_bench.models.zoo import make_model
from consensus_bench.synth import BENCHMARK_CONFIGS, CARRIER_GROUP, PlantedTruth
from consensus_bench.voting import (AGGS, admission, admitted, admitted_shared, aggregate,
                                    copeland_admits)


@pytest.fixture(scope='module', params=['sepsis', 'drought'])
def cohort(request, tmp_path_factory):
    base = tmp_path_factory.mktemp(request.param)
    if request.param == 'sepsis':
        raw = fixtures.make_sepsis(str(base / 'raw'), n_patients=120)
        kw = {'max_patients': None}
    else:
        raw = fixtures.make_drought(str(base / 'raw'), n_counties=16)
        kw = {'n_counties': None, 'every': 4}
    sp = load_cohort(request.param, raw_dir=raw, cache_dir=str(base / 'cache'), verbose=False, **kw)
    return request.param, sp, build_groups(request.param, sp['train'])


def test_loader_contract(cohort):
    name, sp, groups = cohort
    lay = sp['train'].layout
    for d in sp.values():
        assert d.node.shape[1:] == (lay.num_units, d.node.shape[2], lay.num_feats)
        assert np.isfinite(d.node).all() and np.isfinite(d.glob).all()
        assert d.time_bin.max() < lay.num_bins
    validate_groups(groups, sp['train'].num_global, lay.num_units, lay.num_feats)


def test_planted_truth(cohort):
    name, sp, groups = cohort
    pt = PlantedTruth(sp, groups, signal=0.6)
    for fam, strength in BENCHMARK_CONFIGS[:2] + [('temporal', 'strong')]:
        b = pt.make(fam, strength)
        assert set(b) >= {'train', 'val', 'test_iid', 'test_shift', 'truth', 'meta'}
        # the synthetic outcomes are the same in every configuration
        np.testing.assert_array_equal(b['test_iid'].event, pt.outcomes['test'][0])
        np.testing.assert_array_equal(b['test_iid'].event, b['test_shift'].event)
    assert all(g in pt.groups for g in CARRIER_GROUP.values())
    assert pt.truth()['contrib'].shape == (len(sp['test']), len(pt.groups))


@pytest.mark.parametrize('model', ['mamba', 'transformer', 'neural_ode', 'additive', 'xgb'])
def test_models_fit_and_attribute(cohort, model):
    name, sp, groups = cohort
    kw = {'max_epochs': 1} if model in ('mamba', 'transformer', 'neural_ode') else \
        {'max_steps': 20, 'lambdas': (1e-1,)} if model == 'additive' else {'max_rounds': 10}
    m = make_model(model, device='cpu', **kw).fit(sp['train'], sp['val'], seed=0)
    hz = m.predict_hazards(sp['test'])
    assert hz.shape == (len(sp['test']), sp['test'].layout.num_bins)
    assert ((hz > 0) & (hz < 1)).all()
    a = group_attribution(m, sp['test'], groups)
    assert a['attr'].shape == (len(sp['test']), len(groups))


def test_deep_models_are_seeded(cohort):
    name, sp, _ = cohort
    torch.set_num_threads(1)
    h = [make_model('mamba', device='cpu', max_epochs=1).fit(sp['train'], sp['val'], seed=3)
         .predict_hazards(sp['test']) for _ in range(2)]
    np.testing.assert_array_equal(h[0], h[1])


def _toy_ranks(M=6, N=200, G=10, seed=0):
    rng = np.random.default_rng(seed)
    imps = {f'm{i}': np.abs(rng.standard_normal((N, G))) for i in range(M)}
    return imps, {m: rank_normalize(v) for m, v in imps.items()}


def test_voting_rules():
    imps, ranks = _toy_ranks()
    members = list(imps)
    for agg in AGGS:
        if agg in ('lineage mean', 'unanimity'):
            continue
        assert aggregate(agg, imps, ranks, members).shape == (200, 10)
    for agg in [a for a in AGGS if a != 'lineage mean']:
        assert 0.0 <= admission(agg, imps, ranks, members, 0) <= 1.0
    # unanimity admits a group only when every member does, so never more often than any member
    solo = min(admission('mean rank', imps, ranks, [m], 0) for m in members)
    assert admission('unanimity', imps, ranks, members, 0) <= solo
    assert copeland_admits(ranks, members, 0).shape == (200,)


def test_mean_rank_admits_unanimous_top_group():
    imps, ranks = _toy_ranks()
    for m in imps:
        imps[m][:, 3] = 100.0                    # every member ranks group 3 first
        ranks[m] = rank_normalize(imps[m])
    members = list(imps)
    assert admission('mean rank', imps, ranks, members, 3) == 1.0
    assert admission('unanimity', imps, ranks, members, 3) == 1.0
    assert copeland_admits(ranks, members, 3).all()


def test_tie_sharing():
    cons = np.array([[0.9, 0.5, 0.5, 0.5, 0.5, 0.1]])       # groups 1-4 tie for places 2-5
    assert admitted(cons, 4, k=4) == 0.0                     # argsort puts the last tied group out
    np.testing.assert_allclose(admitted_shared(cons, 4), [0.75])
