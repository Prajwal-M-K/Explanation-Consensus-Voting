"""Resumable run units.

A "run" = one zoo member x one feature/synthetic configuration x one seed:
    fit on train (early stopping on val) -> evaluate every test split ->
    group attribution on the attribution split -> save everything.
Attribution is computed inside the run, while the model is in memory, because
static members are not persisted (a fitted RSF is hundreds of MB). If a run's
record already exists in the store it is loaded instead of retrained, so a
disconnected sweep resumes where it stopped.
"""

import json
import time
from typing import Dict, List, Optional

import numpy as np

from .attribution import group_attribution
from .data.survdata import SurvData
from .models.zoo import DEEP_ARCH_VERSION, DeepZooModel, MODEL_FAMILY, evaluate_hazards, make_model, seed_ensemble

DEEP_MODELS = ('mamba', 'transformer', 'neural_ode')


def _deep_kw(model_name: str, model_kw: Optional[Dict] = None) -> str:
    """The effective training settings of a deep member, in a comparable form."""
    kw = {**DeepZooModel.TRAIN_KW.get(model_name, {}), **(model_kw or {})}
    return json.dumps(kw, sort_keys=True, default=float)


def is_current(store, stage: str, config: str, model_name: str, seed: int,
               model_kw: Optional[Dict] = None) -> bool:
    """A stored run counts as done unless it is a deep member trained with another architecture
    version (models.zoo.DEEP_ARCH_VERSION) or with different training settings; those are retrained
    and overwritten. Static members never go stale."""
    if not store.exists(stage, config, model_name, seed):
        return False
    if model_name not in DEEP_MODELS:
        return True
    rec, _ = store.load(stage, config, model_name, seed)
    stored = rec.get('train_kw', DeepZooModel.TRAIN_KW.get(model_name, {}))
    return (rec.get('arch') == DEEP_ARCH_VERSION
            and json.dumps(stored, sort_keys=True, default=float) == _deep_kw(model_name, model_kw))


def run_member(store, stage: str, config: str, model_name: str, seed: int,
               train: SurvData, val: SurvData, tests: Dict[str, SurvData],
               groups: Optional[Dict] = None, attr_split: Optional[str] = None,
               device: Optional[str] = None, save_weights: bool = True, verbose: bool = False,
               model_kw: Optional[Dict] = None):
    if is_current(store, stage, config, model_name, seed, model_kw):
        return store.load(stage, config, model_name, seed)
    t0 = time.time()
    m = make_model(model_name, device=device, **(model_kw or {}))
    m.fit(train, val, seed=seed, verbose=verbose)
    fit_secs = time.time() - t0
    rec = {'stage': stage, 'config': config, 'model': model_name, 'seed': seed,
           'family': MODEL_FAMILY[model_name], 'fit_secs': round(fit_secs, 1),
           'fit_info': {k: v for k, v in m.fit_info.items() if k != 'history'}}
    if hasattr(m, 'arch'):
        rec['arch'] = m.arch
        rec['train_kw'] = json.loads(_deep_kw(model_name, model_kw))
    arrays = {}
    for split, d in tests.items():
        ev = m.evaluate(d)
        rec[f'cindex_{split}'] = ev['cindex']
        arrays[f'hazards_{split}'] = ev['hazards']
        arrays[f'event_{split}'] = d.event
        arrays[f'time_{split}'] = d.time
        arrays[f'pid_{split}'] = np.asarray(d.patient_id)
    if groups is not None:
        a = group_attribution(m, tests[attr_split], groups)
        arrays['attr'] = a['attr']
        arrays['attr_risk'] = a['risk']
        rec['groups'] = a['groups']
        rec['attr_split'] = attr_split
    rec['total_secs'] = round(time.time() - t0, 1)
    store.save(stage, config, model_name, seed, rec, arrays,
               zoo_model=m if (save_weights and hasattr(m, 'save')) else None)
    if verbose:
        cs = ' | '.join(f"{k[7:]} C {v:.4f}" for k, v in rec.items() if k.startswith('cindex_'))
        print(f"  [{stage}/{config}] {model_name} s{seed}: {cs}  ({rec['total_secs']:.0f}s)")
    return rec, arrays


def run_sweep(store, stage: str, config: str, models: List[str], seeds: List[int],
              train, val, tests, groups=None, attr_split=None, device=None, verbose=True,
              save_weights: bool = True, model_kw: Optional[Dict[str, Dict]] = None) -> None:
    for name in models:
        for s in seeds:
            done = is_current(store, stage, config, name, s, (model_kw or {}).get(name))
            rec, _ = run_member(store, stage, config, name, s, train, val, tests, groups, attr_split,
                                device=device, save_weights=save_weights, verbose=False,
                                model_kw=(model_kw or {}).get(name))
            if verbose:
                cs = ' | '.join(f"{k[7:]} C {v:.4f}" for k, v in rec.items() if k.startswith('cindex_'))
                print(f"  [{stage}/{config}] {name:11s} s{s:<4d} {'(loaded) ' if done else ''}{cs}")


# ---------------------------------------------------------------------------
# Collecting stored runs
# ---------------------------------------------------------------------------
def load_evals(store, stage, config, model, seeds, split='test') -> List[Dict]:
    out = []
    for s in seeds:
        _, arr = store.load(stage, config, model, s)
        ev = {'event': arr[f'event_{split}'].astype(int), 'time': arr[f'time_{split}'].astype(float),
              'patient_id': arr[f'pid_{split}']}
        hz = arr[f'hazards_{split}']
        e = evaluate_hazards(hz, _Labels(ev))
        out.append(e)
    return out


def ensemble_eval(store, stage, config, model, seeds, split='test') -> Dict:
    return seed_ensemble(load_evals(store, stage, config, model, seeds, split))


def load_attr(store, stage, config, models, seeds) -> Dict[str, np.ndarray]:
    """{model: [S, N, G]} signed attributions, plus the group names under key '_groups'."""
    out, names = {}, None
    for m in models:
        mats = []
        for s in seeds:
            rec, arr = store.load(stage, config, m, s)
            mats.append(arr['attr'])
            names = rec['groups']
        out[m] = np.stack(mats)
    out['_groups'] = names
    return out


class _Labels:
    """Minimal SurvData stand-in so evaluate_hazards can score stored predictions."""

    def __init__(self, ev):
        self._ev = ev

    def eval_template(self):
        return dict(self._ev)
